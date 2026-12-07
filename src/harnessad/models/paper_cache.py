from collections import defaultdict
from contextlib import contextmanager, nullcontext
from pathlib import Path
import fcntl
import subprocess
import sys
import uuid

from harnessad.core.common import FrozenCodeChanged, digest, executable_path, immutable_json, read_json, source_identity, write_json
from harnessad.models.serving.lifecycle import cleanup_managed, cleanup_owned
from harnessad.models.serving.managed_jobs import jobs_root
from harnessad.layout import PACKAGE_ROOT
from harnessad.models.detectors import configure_services
from harnessad.models.serving import cached_resident, reference_cache as rpc_cache, resident
from harnessad.workflows.planning import category

DEFAULT_PROFILE = PACKAGE_ROOT / 'configs/serving/reference_cache_group_gpu0.json'
PLACEMENT_KEYS = ('cache_gpu', 'dino_gpu', 'vfm_gpu')
TUNING_KEYS = {
    'max_cache_bytes', 'reserve_bytes', 'max_cpu_cache_bytes', 'cpu_reserve_bytes',
    'query_block', 'reference_block', 'read_concurrency', 'max_pending_searches',
}

def _settings(profile):
    parent = Path.cwd()
    if isinstance(profile, (str, Path)):
        path = Path(profile).expanduser().resolve(strict=True)
        profile = read_json(path)
        parent = path.parent
    placements = set(PLACEMENT_KEYS)
    if (not isinstance(profile, dict) or not placements <= set(profile)
            or set(profile) - placements - TUNING_KEYS - {'reference_mirror'}):
        raise ValueError('Reference cache profile requires cache_gpu, dino_gpu and vfm_gpu')
    values = read_json(DEFAULT_PROFILE)
    for key in set(profile) - {'reference_mirror'}:
        value = profile[key]
        minimum = 0 if key in placements or key.startswith('max_') and key.endswith('_bytes') else 1
        if type(value) is not int or value < minimum:
            raise ValueError(f'Invalid reference cache setting: {key}')
        if key in TUNING_KEYS:
            values[key] = value
    if 'reference_mirror' in profile:
        mirror = (parent / Path(profile['reference_mirror']).expanduser()).resolve(strict=True)
        if not mirror.is_dir():
            raise ValueError('The reference mirror must be an existing directory')
        values['reference_mirror'] = str(mirror)
    values['physical_gpu_index'] = profile['cache_gpu']
    return {key: profile[key] for key in PLACEMENT_KEYS}, values

def load_cache_profile(profile):
    placement, settings = _settings(profile)
    tunings = TUNING_KEYS | {'reference_mirror'}
    return dict(placement, **{key: value for key, value in settings.items() if key in tunings})

def _visible_devices(placement):
    result = subprocess.run(
        ['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader'],
        check=True, capture_output=True, text=True,
    )
    devices = {}
    for line in result.stdout.splitlines():
        index, uuid_value = line.split(',', 1)
        devices[int(index)] = {'index': int(index), 'uuid': uuid_value.strip()}
    if any(index not in devices for index in placement.values()):
        raise ValueError('A requested reference cache or detector GPU is unavailable')
    return {key: devices[index] for key, index in placement.items()}

def _task_binding(row):
    value = {key: row[key] for key in (
        'id', 'source', 'category', 'canonical_category', 'object_id', 'sha256', 'pixel_sha256',
    ) if key in row}
    if row.get('views'):
        value['views'] = [_task_binding(view) for view in row['views']]
    return value

def _registered_groups(groups, managed=False):
    rounds = []
    for index, rows in enumerate(groups):
        by_category = defaultdict(list)
        for row in rows:
            by_category[category(row)].append(row['id'] if managed else _task_binding(row))
        if not by_category:
            raise ValueError('An empty Detection group cannot open a reference cache')
        group_id = f'paper_{index + 1:04d}'
        members = [
            {'category': name, 'manifest': {'identity': f'{group_id}-{i}' if managed else digest(items)}}
            for i, (name, items) in enumerate(by_category.items(), 1)
        ]
        rounds.append({
            'id': group_id, 'manifest': {'identity': group_id if managed else digest(members)},
            'members': members,
        })
    if not rounds:
        raise ValueError('Reference caching requires a registered Detection group')
    return rounds

def _worker_config(config, output, *, managed=False):
    keys = ('assets', 'protocol', 'target_categories', 'online_reference_bank', 'dataset_isolation')
    worker = {key: config[key] for key in keys if key in config}
    bank = worker.get('online_reference_bank', {})
    if not bank.get('enabled'):
        raise ValueError('The reference cache requires online normal visual memory')
    if not Path(bank['store']).resolve().is_relative_to(output):
        raise ValueError('The reference store must belong to this HarnessAD run')
    for family in ('anomalydino', 'anomalyvfm'):
        assets = [asset for asset in worker['assets'].values()
                  if asset['family'] == family and asset.get('mode') != 'precomputed']
        if managed and family == 'anomalyvfm':
            if len({executable_path(asset['python']) for asset in assets}) != 1:
                raise ValueError('Managed reference caching requires VFM assets with one shared Python executable')
        elif len(assets) != 1:
            raise ValueError(f'This reference cache needs a single live {family} asset')
    return worker

@contextmanager
def reference_cache(config, output, groups, *, profile=None, managed=False):
    output = Path(output).resolve()
    if managed:
        jobs_root(output)
    if profile is None:
        yield lambda _index: nullcontext()
        return

    placement, settings = _settings(profile)
    config = _worker_config(config, output, managed=managed)
    groups = tuple(tuple(rows) for rows in groups)
    rounds = _registered_groups(groups, managed)
    task_bindings = [] if managed else [{row['id']: _task_binding(row) for row in rows} for rows in groups]
    identity = output.name if managed else digest(dict(config=config, rounds=rounds, profile=settings,
                                                        placements=placement, core_identity=source_identity()))
    plan = {'protocol': 'harnessad_paper_cache_plan_v1', 'version': 3, 'rounds': rounds}
    root = output / 'dino_cache' if managed else output
    with (root / 'reference_cache.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        service_root = root / ('services' if managed else 'reference_services')
        service_root.mkdir(exist_ok=True)
        admission = service_root / 'admission.json'
        binding = {'identity': identity}
        if not managed:
            if admission.exists() and read_json(admission) != binding:
                raise FrozenCodeChanged('Reference cache run admission changed')
            immutable_json(admission, binding)
        folder = service_root / uuid.uuid4().hex
        folder.mkdir(mode=0o700)
        config_path = folder / 'worker_config.json'
        plan_path = folder / 'plan.json'
        immutable_json(config_path, config)
        immutable_json(plan_path, plan)
        devices = _visible_devices(placement)
        owned = []
        tokens = None
        tasks = {}
        installed = False

        def scope_provider(sample):
            if (tokens is None or category(sample) not in tokens
                    or (not managed and tasks.get(sample['id']) != _task_binding(sample))):
                raise FrozenCodeChanged('Detection attempted to use a reference cache outside its active group')
            return tokens[category(sample)]

        @contextmanager
        def group_scope(index):
            nonlocal tokens, tasks
            if type(index) is not int or not 0 <= index < len(rounds) or tokens is not None:
                raise ValueError('Invalid or overlapping reference cache group')
            selected = rounds[index]
            opened = client.begin_group(
                selected['id'], campaign_id=identity, group_identity=selected['manifest']['identity'],
                members=[{'subclass_id': item['category'], 'manifest_identity': item['manifest']['identity']}
                         for item in selected['members']],
            )
            tasks = {} if managed else task_bindings[index]
            tokens = opened['child_scopes']
            try:
                yield
            finally:
                failed = sys.exc_info()[0] is not None
                tokens = None
                tasks = {}
                try:
                    receipt = client.end_group(opened['group_scope'])
                    publish = write_json if managed else immutable_json
                    publish(folder / f'{selected["id"]}_closed.json', receipt)
                except (FrozenCodeChanged, rpc_cache.ReferenceCacheFailure, OSError):
                    if not failed:
                        raise

        try:
            options = {'managed': True} if managed else {}
            cache = rpc_cache.start(output, folder / 'cache', config, settings, devices['cache_gpu'],
                                    reference_roots=[Path(config['online_reference_bank']['store'])],
                                    config_path=config_path, paper_plan=plan_path, request_identity=identity,
                                    **options)
            owned.append(cache)
            dino = cached_resident.start_dino_service(output, folder, devices['dino_gpu'], config,
                                                      config_path=config_path, **options)
            owned.append(dino)
            vfm = resident.start_service(output, folder, 'anomalyvfm', devices['vfm_gpu'], config,
                                         config_path=config_path, **options)
            owned.append(vfm)
            dino_model = next(name for name, asset in config['assets'].items()
                              if asset['family'] == 'anomalydino' and asset.get('mode') != 'precomputed')
            execution = {
                'run': str(output), 'folder': str(folder), 'identity': identity, 'dino_model': dino_model,
                'managed': managed,
                'workers': {'anomalydino': dino, 'anomalyvfm': vfm},
            }
            client = rpc_cache.Client(cache)
            client.health()
            cached_resident.install(execution, cache, scope_provider)
            installed = True
            yield group_scope
        finally:
            failed = sys.exc_info()[0] is not None
            if installed:
                configure_services()
            receipt = cleanup_managed(owned) if managed else cleanup_owned(owned, resident.stop_owned)
            write_json(folder / 'owned_services_cleanup.json', receipt)
            if not receipt['completed'] and not failed:
                raise RuntimeError('One or more owned numerical services did not exit')
