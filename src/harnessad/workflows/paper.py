from collections import OrderedDict
from contextlib import ExitStack, nullcontext
from copy import deepcopy
import json
import os
from pathlib import Path
from threading import Lock
from types import SimpleNamespace

from harnessad.core.common import FrozenCodeChanged, digest, read_json, sha, source_identity, write_json
from harnessad.core.data import load_manifest, pixel_hash, public_sample, same_source, source_aliases
from harnessad.core.managed_runtime import PauseRequested
from harnessad.layout import PACKAGE_ROOT
from harnessad.models.visual_memory import memory_category_key
from harnessad.learning.paper_policy import (
    EXPERIMENT_FINAL, IDENTITY, INITIAL, component_versions, export_final_policy, for_detection,
    initial_experiment_policy, read_experiment_policy, read_final_policy, read_version, save_version, select_version,
    version,
)
from harnessad.learning.policy_authoring import version_overrides
from harnessad.orchestration.paper import Evolution, sealed_receipt, trajectory_class
from harnessad.workflows.normal_regions import campaign_lock

RUN_PROTOCOL = 'harnessad_run_v5'
SUBCLASSES_PER_GROUP = 4
AUDIT_GROUP_SIZE = 32

DATASETS = {
    'visa-dr': {'visa', 'visa_dr', 'visa-dr'},
    'sdd': {'sdd'},
    'dtd': {'dtd', 'dtd_synthetic'},
    'wfdd': {'wfdd'},
    'mvtec-ad': {'mvtec', 'mvtec_ad', 'mvtec-ad'},
}
BACKBONES = {
    'deepseek': dict(model='deepseek-v4.1-flash', reasoning_effort='low'),
    'mimo': dict(model='mimo-v2.6-flash', reasoning_effort='low'),
    'luna': dict(model='gpt-6-luna', reasoning_effort='low'),
    'qwen': dict(model='qwen3.8-flash', reasoning_effort='low'),
}

TRANSPORT_SETTINGS = {'stream_first_byte_timeout_seconds', 'stream_idle_timeout_seconds', 'timeout_retries'}

def validate_transport_settings(value):
    if not isinstance(value, dict) or set(value) - TRANSPORT_SETTINGS:
        raise ValueError('Unknown transport override')
    for name in TRANSPORT_SETTINGS - {'timeout_retries'}:
        if name in value and (type(value[name]) is not int or value[name] < 1):
            raise ValueError(f'{name} must be a positive number of seconds')
    retries = value.get('timeout_retries', 0)
    if type(retries) is not int or not 0 <= retries <= 3:
        raise ValueError('timeout_retries must be an integer between 0 and 3')

def _merge(default, override, name):
    if not isinstance(override, dict):
        raise ValueError(f'{name} must be an object')
    return dict(default, **override)

def _uses_detector_consensus(assets):
    return {'anomalydino', 'anomalyvfm'} <= {asset['family'] for asset in assets.values()}

def _seed_detector_profiles(config, thresholds):
    from harnessad.inspection.decision import policy, profile_binding, profile_key, validate_profile

    decision_config = dict(config, policy_dir=str(PACKAGE_ROOT / 'policies' / 'paper'))
    decision = policy(decision_config)
    profiles = {}
    for model_id, threshold in thresholds.items():
        binding = profile_binding(decision_config, model_id, 'full_image', decision=decision)
        profile = validate_profile(dict(binding, threshold=threshold,
            threshold_profile_id=digest(['configured_detector_threshold', binding, threshold])))
        key = profile_key(profile)
        if key in profiles and profiles[key] != profile:
            raise ValueError('Conflicting thresholds for the same detector score binding')
        profiles[key] = profile
    return profiles

def _config(path, output, backbone, stage, *, start, managed=False, base=None, network=None):
    user = path if isinstance(path, dict) else read_json(path)
    allowed = {'api', 'assets', 'budget', 'paper_memory', 'network', 'online_reference_bank',
               'context_management', 'max_turns', 'max_tool_calls', 'cache_profile',
               'maintainer_workers', 'pixel_threshold', 'detection_workers', 'memory_order',
               'detection_workers_per_subclass', 'subclasses_per_group', 'audit_group_size',
               'detector_thresholds'}
    if not isinstance(user, dict) or set(user) - allowed:
        raise ValueError('Use the current HarnessAD configuration fields')
    for name in ('subclasses_per_group', 'audit_group_size'):
        if name in user:
            if stage != 'evolve' or type(user[name]) is not int or user[name] < 1:
                raise ValueError(f'{name} must be a positive integer for Evolution')
    config = read_json(PACKAGE_ROOT / 'configs' / 'default.json')
    defaults = dict(config['api'], **BACKBONES[backbone])
    api = _merge(defaults, user.get('api', {}), 'api')
    allowed_api = set(defaults) | {'model_compatibility', 'thinking'}
    if managed:
        allowed_api |= TRANSPORT_SETTINGS
        validate_transport_settings({key: api[key] for key in TRANSPORT_SETTINGS if key in api})
    if set(api) - allowed_api:
        raise ValueError('Unknown API generation setting')
    if api['format'] != 'responses' or api['retries'] != 0:
        raise ValueError('HarnessAD requires Responses streaming and zero implicit HTTP retries')
    if set(user.get('budget', {})) - {'limit_cny', 'allow_unpriced_campaign', 'unpriced_authorization'}:
        raise ValueError('Unrecognized budget setting')
    if 'paper_memory' not in user:
        raise ValueError('Supply the explicit visual-memory thresholds in paper_memory')
    from harnessad.models.visual_memory import memory_policy
    memory = _merge({}, user['paper_memory'], 'paper_memory')
    if start is not None:
        memory['normal_confidence_threshold'] = start['components']['memory']['normal_confidence_threshold']
    config['paper_memory'] = memory
    memory_policy(config)
    if stage == 'evaluate' and config['paper_memory']['role'] != 'inference':
        raise ValueError('Evaluation visual memory cannot be exported for adaptation')
    assets = deepcopy(user.get('assets', {}))
    from harnessad.inspection.routing import validate_assets
    validate_assets(assets)
    consensus = managed and _uses_detector_consensus(assets)
    if 'detector_thresholds' in user:
        thresholds = user['detector_thresholds']
        if not consensus or not isinstance(thresholds, dict) or set(thresholds) - assets.keys():
            raise ValueError('Set detector_thresholds by registered model ID in a named two-detector experiment')
    for asset in assets.values():
        if asset.get('mode', 'online') != 'online':
            raise ValueError('Paper runs require live detector assets')
        model_field = 'backbone' if asset['family'] == 'anomalydino' else 'checkpoint'
        if not Path(asset.get('python', '')).is_absolute():
            raise ValueError('Use an absolute detector environment executable')
        if managed:
            if not asset.get(model_field):
                raise ValueError(f'Detector asset requires {model_field}')
        else:
            files = asset.get('files')
            if not isinstance(files, dict) or asset.get(model_field) not in files:
                raise ValueError('Each detector must pin its model asset by SHA-256')
            for file, expected in files.items():
                source = Path(file)
                if not source.is_absolute() or sha(source) != expected:
                    raise FrozenCodeChanged('An external detector or adapter file differs from its pinned SHA-256')
        if asset['family'] == 'anomalydino':
            if asset.get('bank_format') != 'online_normal_references_v1':
                raise ValueError('Paper AnomalyDINO uses the run-local online normal bank')
        elif not managed:
            from harnessad.models.vfm_backend import verified_paths
            verified_paths(asset)
    online = any(asset['family'] == 'anomalydino' for asset in assets.values())
    bank = user.get('online_reference_bank', {})
    if not isinstance(bank, dict) or set(bank) - {'crop_size', 'minimum_crop', 'reference_block', 'category_protocol'}:
        raise ValueError('Reference store, governance and categories are owned by this run')
    if 'category_protocol' in bank and bank['category_protocol'] not in ('legacy', 'visual_v2'):
        raise ValueError('category_protocol must be legacy or visual_v2')
    config.update(api=api, assets=assets, context_management=user.get('context_management', {}),
                  budget=dict(_merge(config['budget'], user.get('budget', {}), 'budget'),
                              ledger=str(output / 'usage.json')),
                  online_reference_bank=dict(bank, enabled=online, governance=False,
                                             store=str(output / ('dino_cache/bank' if managed else 'reference_memory'))),
                  _reference_stage='test' if stage == 'evaluate' else 'train',
                  _select_heatmap=True)
    if consensus:
        config['_paper_detector_consensus'] = True
    for name in ('max_turns', 'max_tool_calls'):
        limit = user.get(name, config[name])
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError(f'{name} must be a positive integer or null')
        config[name] = limit
    worker_count = user.get('maintainer_workers', 4)
    if type(worker_count) is not int or not 1 <= worker_count <= 9:
        raise ValueError('maintainer_workers must be between 1 and 9')
    for name in ('detection_workers', 'detection_workers_per_subclass'):
        limit = user.get(name)
        if limit is not None and (type(limit) is not int or not 1 <= limit <= 64):
            raise ValueError(f'{name} must be between 1 and 64')
    memory_order = user.get('memory_order', 'subclass_serial')
    if memory_order not in ('subclass_serial', 'rolling'):
        raise ValueError('memory_order must be subclass_serial or rolling')
    cache_profile = user.get('cache_profile')
    if isinstance(cache_profile, str):
        directory = base if isinstance(path, dict) else Path(path).resolve().parent
        cache_profile = (directory / cache_profile).resolve()
        profile = read_json(cache_profile)
        if 'reference_mirror' in profile:
            profile['reference_mirror'] = str((cache_profile.parent / profile['reference_mirror']).resolve())
        cache_profile = profile
    extra_options = {name: user[name] for name in (
        'detection_workers', 'detection_workers_per_subclass', 'memory_order',
        'subclasses_per_group', 'audit_group_size',
    ) if user.get(name) is not None}
    return config, dict(network=network if network is not None else user.get('network'), cache_profile=cache_profile,
                        maintainer_workers=worker_count, pixel_threshold=user.get('pixel_threshold', 'quantile_99'), **extra_options)

def _inputs(args, config, *, subclasses_per_group=SUBCLASSES_PER_GROUP, audit_group_size=AUDIT_GROUP_SIZE):
    manifest_path = Path(args.manifest).resolve()
    manifest = load_manifest(manifest_path)
    rows = deepcopy(manifest['rows'])
    if not rows:
        raise ValueError('A manifest must declare at least one image')
    for row in rows:
        if args.stage in ('evaluate', 'evolve') and (type(row.get('label')) is not int or row['label'] not in (0, 1)):
            raise ValueError('Evolution and evaluation require binary image-level labels')
        if len({view['id'] for view in [row, *row.get('views', [])]}) != len(row.get('views', [])) + 1:
            raise ValueError('A task has repeated view IDs')
        for view in [row, *row.get('views', [])]:
            view['image'] = str((manifest_path.parent / view['image']).resolve())
            if args.stage == 'evaluate' and view.get('mask'):
                view['mask'] = str((manifest_path.parent / view['mask']).resolve())
    if args.stage != 'evolve':
        if args.stage == 'evaluate':
            sources = DATASETS[args.dataset]
            if any(row['split'] != 'test' or str(row['source']).strip().casefold() not in sources for row in rows):
                raise ValueError('Evaluation requires a single named test dataset with its original inventory')
        elif config['paper_memory']['role'] == 'adaptation_source' and any(
                row['split'] != 'train' or row.get('private') for row in rows):
            raise ValueError('Adaptation memory requires training-authorized images')
        elif len({source_aliases(row['source']) for row in rows}) != 1:
            raise ValueError('A Detection run starts a separate memory store for each dataset')
        return manifest['identity'], [rows]
    candidates = OrderedDict()
    role = config['paper_memory']['role']
    from harnessad.assessment.evolution_metrics import _discovery
    for row in rows:
        if row['split'] not in ('train', 'development') or (role == 'adaptation_source' and row['split'] != 'train'):
            raise ValueError('Evolution consumes declared discovery samples only')
        for view in [row, *row.get('views', [])]:
            _discovery(view)
        key = memory_category_key(row)
        candidates.setdefault(key, []).append(row)
    subclasses = list(candidates.values())
    groups = []
    for index in range(0, len(subclasses), subclasses_per_group):
        cohort = subclasses[index:index + subclasses_per_group]
        interleaved = []
        for pos in range(max(map(len, cohort))):
            for subclass_index, items in enumerate(cohort):
                if pos < len(items):
                    interleaved.append((subclass_index, pos, items[pos]))
        for offset in range(0, len(interleaved), audit_group_size):
            chunk = interleaved[offset:offset + audit_group_size]
            chunk.sort(key=lambda item: (item[0], item[1]))
            groups.append([row for _, _, row in chunk])
    return manifest['identity'], groups

def _validate_assets(assets, groups, stage, *, checked=True):
    from harnessad.inspection.routing import applicability_error
    from harnessad.models.vfm_backend import verified_paths

    for asset in assets.values():
        python_bin = Path(asset.get('python', ''))
        if not python_bin.is_absolute() or not python_bin.is_file():
            raise ValueError(f'Detector python executable does not exist: {python_bin}')
        model_field = 'backbone' if asset['family'] == 'anomalydino' else 'checkpoint'
        model_path = Path(asset.get(model_field, ''))
        if not model_path.is_absolute() or not model_path.is_file():
            raise ValueError(f'Detector {model_field} must be an existing absolute file: {model_path}')
        if asset['family'] == 'anomalyvfm':
            verified_paths(asset)
    sources = {row['source'] for rows in groups for row in rows}
    if stage == 'evaluate':
        _validate_exclusion(assets, sources, groups=groups, checked=checked)
    for item in (row for rows in groups for row in rows):
        for family in ('anomalydino', 'anomalyvfm'):
            if not any(asset['family'] == family and applicability_error(
                    asset, {'protocol': 'adaptation'}, item, allow_unselected=True) is None
                       for asset in assets.values()):
                raise ValueError(f'No eligible {family} asset for {item["source"]}/{item["category"]}')

def _validate_self_adaptation(self_adaptation, groups, *, checked=False):
    from harnessad.core.isolation import keys as isolation_keys
    from harnessad.models.vfm_adapt import ADAPTATION_EXPOSURE_PROTOCOL, SELF_ADAPTATION_PROTOCOL

    if (not isinstance(self_adaptation, dict)
            or self_adaptation.get('protocol') != SELF_ADAPTATION_PROTOCOL
            or self_adaptation.get('authority') != 'prediction_pseudo_labels'
            or self_adaptation.get('ground_truth_used') is not False
            or not isinstance(self_adaptation.get('training_sources'), list)
            or not self_adaptation['training_sources']
            or type(self_adaptation.get('steps')) is not int or self_adaptation['steps'] < 1
            or not isinstance(self_adaptation.get('exposure_manifest'), str)):
        raise ValueError('Invalid AnomalyVFM prediction-only self_adaptation provenance')
    history = self_adaptation.get('history')
    if not isinstance(history, list) or not history:
        raise ValueError('AnomalyVFM self_adaptation provenance requires non-empty round history')
    declared_sources = set(self_adaptation['training_sources'])
    history_sources = set()
    for entry in history:
        if (not isinstance(entry, dict)
                or not isinstance(entry.get('training_sources'), list)
                or not entry['training_sources']
                or type(entry.get('steps')) is not int or entry['steps'] < 1):
            raise ValueError('Invalid AnomalyVFM self_adaptation round history entry')
        history_sources.update(entry['training_sources'])
    if not history_sources <= declared_sources:
        raise ValueError('AnomalyVFM self_adaptation training_sources dropped historical adaptation sources')
    exposure_path = Path(self_adaptation['exposure_manifest'])
    if not exposure_path.is_file():
        raise ValueError(f'Missing AnomalyVFM self_adaptation exposure manifest: {exposure_path}')
    if checked:
        expected_sha = self_adaptation.get('exposure_sha256')
        if not isinstance(expected_sha, str) or sha(exposure_path) != expected_sha:
            raise FrozenCodeChanged('AnomalyVFM self_adaptation exposure manifest changed')
    exposure = read_json(exposure_path)
    if not isinstance(exposure, dict) or exposure.get('protocol') != ADAPTATION_EXPOSURE_PROTOCOL:
        raise ValueError('Invalid AnomalyVFM self_adaptation exposure manifest')
    if not groups:
        return
    selection = exposure.get('selection', {})
    exp_lineage, exp_tasks, exp_objects, exp_paths, exp_hashes = (
        set(exposure.get(field, [])) | set(selection.get(field, []))
        for field in ('lineage', 'tasks', 'objects', 'paths', 'hashes')
    )
    for row in (item for grp in groups for item in grp):
        aliases = source_aliases(row['source'])
        if exp_lineage.intersection(public_sample(row)['host_lineage']):
            raise ValueError('AnomalyVFM self_adaptation snapshot overlaps evaluation test lineage')
        for kind, val in isolation_keys(row):
            if f'{kind}:{val}' in exp_lineage:
                raise ValueError('AnomalyVFM self_adaptation snapshot overlaps evaluation test lineage')
            if kind == 'object' and any(f'{alias}:{val}' in exp_objects for alias in aliases):
                raise ValueError('AnomalyVFM self_adaptation snapshot overlaps evaluation test objects')
            if kind == 'task' and any(f'{alias}:{val}' in exp_tasks for alias in aliases):
                raise ValueError('AnomalyVFM self_adaptation snapshot overlaps evaluation test tasks')
            if kind in ('file', 'pixels') and val in exp_hashes:
                raise ValueError('AnomalyVFM self_adaptation snapshot overlaps evaluation test image hashes')
        for view in [row, *row.get('views', [])]:
            vid = view.get('id')
            if vid and any(f'{alias}:{vid}' in exp_tasks for alias in aliases):
                raise ValueError('AnomalyVFM self_adaptation snapshot overlaps evaluation test views')
            if view.get('image') and os.path.realpath(view['image']) in exp_paths:
                raise ValueError('AnomalyVFM self_adaptation snapshot overlaps evaluation test image paths')
            for hfield in ('sha256', 'pixel_sha256'):
                if view.get(hfield) and view[hfield] in exp_hashes:
                    raise ValueError('AnomalyVFM self_adaptation snapshot overlaps evaluation test image hashes')

def _public_self_adaptation(self_adaptation):
    return {
        key: value for key, value in self_adaptation.items()
        if key not in ('exposure_manifest', 'base_asset', 'snapshot')
    }

def _validate_exclusion(assets, sources, *, groups=(), checked=False):
    for source in sources:
        aliases = source_aliases(source)
        fold = {'visa': 'exclude_e', 'visa_dr': 'exclude_e', 'visa-dr': 'exclude_e',
                'mvtec': 'exclude_a', 'mvtec_ad': 'exclude_a', 'mvtec-ad': 'exclude_a'}.get(
                    str(source).strip().casefold())
        matches = [
            asset for asset in assets.values()
            if asset['family'] == 'anomalyvfm'
            and bool(aliases & {str(item).strip().casefold() for item in asset.get('allowed_sources', [])
                                if isinstance(item, str)})
        ]
        if len(matches) != 1:
            raise ValueError(f'Paper evaluation requires one explicitly pinned VFM asset for {source}')
        provenance = matches[0].get('provenance', {})
        declared_fold = provenance.get('fold', '')
        if fold and (not isinstance(declared_fold, str)
                     or not (declared_fold == fold or declared_fold.startswith(fold + '_'))):
            raise ValueError(f'Wrong required AnomalyVFM fold for {source}')
        for name in ('gradient_sources', 'selection_sources', 'stopping_sources'):
            values = provenance.get(name)
            if (not isinstance(values, list) or not values
                    or any(not isinstance(item, str) or not item.strip() for item in values)
                    or aliases.intersection(item.strip().casefold() for item in values)):
                raise ValueError(f'AnomalyVFM {name} must exclude {source} and its aliases')
        if (not same_source(provenance.get('excluded_source'), source)
                or provenance.get('target_labels_used_for_checkpoint_selection') is not False):
            raise ValueError(f'AnomalyVFM exclusion and selection provenance must match {source}')
        self_adaptation = provenance.get('self_adaptation')
        if self_adaptation is not None:
            _validate_self_adaptation(self_adaptation, groups, checked=checked)

def _verify_images(row):
    from harnessad.core.data import validate_image

    for view in [row, *row.get('views', [])]:
        if sha(view['image']) != view['sha256'] or pixel_hash(validate_image(view)) != view['pixel_sha256']:
            raise FrozenCodeChanged('Registered original image or pixels changed')

def _resolve_detection_workers(options, *, has_custom_client):
    explicit = options.get('detection_workers')
    if explicit is not None:
        return explicit
    if has_custom_client and options.get('network') is None:
        return 1
    from harnessad.execution.network import NetworkConfig

    return NetworkConfig.from_dict(options.get('network')).scheduler_workers

def _execute_group_tasks(items, run_one, *, workers, memory_order, check_pause, per_subclass=None,
                         adaptation=None, adaptation_subclasses=()):
    from collections import deque
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
    from contextvars import copy_context

    if not items and not adaptation_subclasses:
        return {}
    if adaptation is None and (workers <= 1 or len(items) == 1):
        settled = {}
        for key, row in items:
            check_pause()
            settled[key] = run_one(key, row)
        return settled

    queues = OrderedDict((subclass, deque()) for subclass in adaptation_subclasses)
    for key, row in items:
        subclass = memory_category_key(row)
        queues.setdefault(subclass, deque()).append((key, row))

    active = list(queues.keys())
    inflight = {subclass: 0 for subclass in active}
    pending = {}
    settled = {}
    cursor = 0
    pause_exc = None
    fitting = None
    adapting = None

    def quotas(available):
        if not available:
            return {}
        if memory_order == 'subclass_serial':
            return {subclass: 1 for subclass in available}
        base, rem = divmod(workers, len(available))
        return {subclass: min(per_subclass or workers, max(1, base + (pos < rem)))
                for pos, subclass in enumerate(available)}

    def may_admit():
        nonlocal pause_exc
        try:
            check_pause()
        except PauseRequested as exc:
            pause_exc = exc
        return pause_exc is None

    executor = ThreadPoolExecutor(max_workers=workers)
    fit_executor = ThreadPoolExecutor(max_workers=1) if adaptation is not None else None
    try:
        while active or pending or fitting is not None:
            for subclass in list(active):
                if (not queues[subclass] and inflight[subclass] == 0
                        and (adaptation is None or (subclass != adapting and not adaptation.ready(subclass)))):
                    active.remove(subclass)
                    cursor = cursor % len(active) if active else 0
            if pause_exc is None and active:
                blocked = set()
                if adaptation is not None:
                    blocked = {subclass for subclass in active if subclass == adapting or adaptation.ready(subclass)}
                    if fitting is None:
                        to_fit = next((subclass for subclass in active
                                       if subclass in blocked and inflight[subclass] == 0), None)
                        if to_fit is not None and may_admit():
                            adapting = to_fit
                            fitting = fit_executor.submit(copy_context().run, adaptation.adapt, to_fit)
                limits = quotas([subclass for subclass in active if subclass not in blocked])
                while pause_exc is None and len(pending) < workers:
                    chosen = None
                    for distance in range(len(active)):
                        pos = (cursor + distance) % len(active)
                        subclass = active[pos]
                        if (subclass in limits and queues[subclass] and inflight[subclass] < limits[subclass]
                                and (adaptation is None or not adaptation.ready(subclass))):
                            chosen = subclass
                            cursor = (pos + 1) % len(active)
                            break
                    if chosen is None or not may_admit():
                        break
                    key, row = queues[chosen].popleft()
                    ctx = copy_context()
                    future = executor.submit(ctx.run, run_one, key, row)
                    pending[future] = (chosen, key)
                    inflight[chosen] += 1
            if not pending and fitting is None:
                break
            done, _ = wait(pending if fitting is None else (*pending, fitting), return_when=FIRST_COMPLETED)
            errors = []
            if fitting in done:
                done.remove(fitting)
                try:
                    fitting.result()
                except PauseRequested as exc:
                    pause_exc = exc
                except BaseException as exc:
                    errors.append(exc)
                fitting = None
                adapting = None
            for future in sorted(done, key=lambda item: pending[item][1]):
                subclass, key = pending.pop(future)
                inflight[subclass] -= 1
                try:
                    settled[key] = future.result()
                except BaseException as exc:
                    errors.append(exc)
            if errors:
                for future in pending:
                    future.cancel()
                raise errors[0]
        if pause_exc is not None:
            raise pause_exc
        if any(queues.values()):
            check_pause()
        return settled
    finally:
        if fit_executor is not None:
            fit_executor.shutdown(wait=True, cancel_futures=True)
        executor.shutdown(wait=True, cancel_futures=True)

def _trace(folder):
    from harnessad.core.json_store import JsonStore

    rows = []
    with JsonStore(folder / 'episode.json', readonly=True) as episode:
        for kind, raw in episode.select('events', ('kind', 'value'), order=('seq',)):
            event = json.loads(raw)
            if kind == 'model_response':
                message = event['response']['choices'][0]['message']
                rows.append(dict(kind=kind, text=(message.get('content') or '')[:1200],
                                 reasoning=(message.get('reasoning_content') or '')[:1200],
                                 tools=message.get('tool_calls', [])))
            if kind == 'detector_observation':
                rows.append({key: event[key] for key in ('status', 'family', 'heatmap_id', 'input_scope',
                    'image_score', 'root_image_id', 'score_fact') if key in event} | {'kind': kind})
            if kind == 'initial_detector_consensus':
                rows.append(dict(kind=kind, views=event))
            if kind in ('tool_result', 'failure', 'detection_terminated', 'direct_submission_rejected'):
                rows.append(dict(kind=kind, detail=json.dumps(event, ensure_ascii=False)[:1200]))
    if len(rows) > 48:
        critical_kinds = {'initial_detector_consensus', 'detector_observation', 'failure',
                          'detection_terminated', 'direct_submission_rejected'}
        middle_critical = [item for item in rows[12:-24] if item.get('kind') in critical_kinds]
        rows = [*rows[:12], *middle_critical, *rows[-24:]]
    return rows

def _inspect(root, config, row, manifest, client, *, ordinal=None):
    from harnessad.inspection.runtime import inspect
    from harnessad.transport.api import APIHTTPFailure
    from harnessad.transport.api_archive import api_scope
    from harnessad.transport.streaming import StreamingTransportFailure

    if ordinal is None:
        folder = root / 'episodes' / digest(row['id'])
        _verify_images(row)
    else:
        folder = root / 'episodes' / f'{ordinal:08d}'
    with api_scope(task_id=row['id'], authority='prediction_only', dataset=row['source']):
        try:
            result = inspect(config, row, folder, manifest, client=client,
                             close_unknown_provider=config.get('_close_unknown_provider', False))
        except (StreamingTransportFailure, APIHTTPFailure) as exc:
            status = exc.details.get('provider', exc.details).get('http_status')
            if type(status) is not int or not (400 <= status < 600):
                raise
            result = dict(status='incomplete', final=None, failure=dict(http_status=status))
    admissions = [
        dict(view_id=view['view_id'], judgment=view['judgment'], confidence=view['confidence'],
             threshold=view['policy']['normal_confidence_threshold'],
             admitted='normal' in view['members'], evidence_gap=view['evidence_gap'])
        for view in (result.get('memory_update') or {}).get('visual_memory', [])
    ]
    return dict(task_id=row['id'], episode=str(folder), terminal=result['status'], final=result.get('final'),
                failure=result.get('failure'), result_identity=digest(result) if ordinal is None else ordinal,
                dino_admissions=admissions)

def _control(root):
    if (root / 'pause.requested').exists():
        raise PauseRequested('Pause requested. Resume with the same frozen configuration and --resume.')

def pause(output):
    root = Path(output).resolve()
    request = root / 'request.json'
    if not request.is_file() or read_json(request).get('protocol') != RUN_PROTOCOL:
        raise ValueError('No current HarnessAD run at this output')
    write_json(root / 'pause.requested', {'requested': True})
    return {'status': 'pause_requested'}

def _source_policy(args, previous):
    supplied = Path(args.policy).resolve() if args.policy else None
    overrides = version_overrides(args.component_version)
    if previous is not None:
        store = Path(previous['component_store'])
        identity = previous['initial_policy']
        if not isinstance(identity, str) or not IDENTITY.fullmatch(identity):
            raise FrozenCodeChanged('Invalid initial policy identity in the run request')
        pinned = store / (identity + '.json')
        if ((args.versions and Path(args.versions).resolve() != store)
                or (supplied is not None and supplied != pinned)):
            raise FrozenCodeChanged('Use the component version directory and policy sealed for this run')
        selected = component_versions(pinned)
        if any(selected[name] != label for name, label in overrides.items()):
            raise FrozenCodeChanged('The requested component versions differ from the sealed run')
        return store, read_version(pinned)
    store = Path(args.versions or (supplied.parent if supplied else 'versions')).resolve()
    if supplied is not None and supplied.parent != store:
        raise ValueError('--policy must name a sealed snapshot in the selected --versions directory')
    path = supplied if supplied is not None else select_version(store, overrides)
    return store, read_version(path) if path is not None else None

def run(args, *, client_factory=None):
    from harnessad.models.paper_cache import reference_cache

    evaluation_policy = None
    if args.stage == 'evaluate':
        if not args.policy:
            raise ValueError('Evaluation requires --policy pointing to a completed Evolution final_policy.json')
        evaluation_policy = read_final_policy(args.policy)
    root = Path(args.output).resolve()
    with campaign_lock(root):
        request_path = root / 'request.json'
        previous = read_json(request_path) if request_path.is_file() else None
        if previous is not None and (not isinstance(previous, dict)
                                     or previous.get('protocol') != RUN_PROTOCOL
                                     or previous.get('stage') != args.stage):
            raise FrozenCodeChanged('Use a fresh output directory for the current run protocol and stage')
        if evaluation_policy is not None:
            store, start = root / 'versions', evaluation_policy['version']
        else:
            store, start = _source_policy(args, previous)
        config, options = _config(args.config, root, args.backbone, args.stage, start=start)
        if args.stage == 'evaluate' and args.dataset != 'visa-dr':
            from harnessad.assessment.paper import validate_pixel_threshold
            validate_pixel_threshold(options['pixel_threshold'])
        manifest, groups = _inputs(
            args,
            config,
            subclasses_per_group=options.get('subclasses_per_group', SUBCLASSES_PER_GROUP),
            audit_group_size=options.get('audit_group_size', AUDIT_GROUP_SIZE),
        )
        if client_factory is None:
            _validate_assets(config['assets'], groups, args.stage)
        elif args.stage == 'evaluate':
            for asset in config['assets'].values():
                self_adapt = (asset.get('provenance') or {}).get('self_adaptation')
                if self_adapt is not None:
                    _validate_self_adaptation(self_adapt, groups, checked=True)
        if start is None:
            start = version(INITIAL, normal_confidence_threshold=config['paper_memory']['normal_confidence_threshold'])
        if previous is not None and start['identity'] != previous['initial_policy']:
            raise FrozenCodeChanged('The starting policy changed. Use a new output.')
        if previous is None and any((root / name).exists() for name in (
                'reference_memory', 'episodes', 'tasks', 'iterations', 'durable_requests')):
            raise FrozenCodeChanged('Use a fresh output directory for a new run and an empty reference bank')
        selected = component_versions(save_version(store, start))
        request = dict(protocol=RUN_PROTOCOL, stage=args.stage, manifest=manifest, dataset=args.dataset,
                       backbone=args.backbone, config=digest(config), runtime=source_identity(),
                       groups=[[row['id'] for row in rows] for rows in groups], options=options,
                       initial_policy=start['identity'], initial_component_versions=selected, component_store=str(store))
        if evaluation_policy is not None:
            request['final_policy_identity'] = evaluation_policy['identity']
        if previous is not None and previous != request:
            raise FrozenCodeChanged('Configuration, scope, policy, or code changed. Use a new output.')
        if previous is None:
            write_json(request_path, request)
        if args.prepare_only:
            return dict(status='prepared', identity=digest(request), policy=start['identity'],
                        component_versions=selected)
        if args.resume:
            (root / 'pause.requested').unlink(missing_ok=True)
        _control(root)
        identity = digest(request)
        if client_factory is None:
            from harnessad.execution.network import NetworkLayer
            from harnessad.transport.preflight import connection_settings
            from harnessad.transport.streaming import install

            connection_settings(config['api'])
            install()
            network = NetworkLayer(root, options['network'], identity=identity).enable_durable_requests(
                buffer_tasks=True)
            def factory(effective):
                client = network.client(effective)
                client.replay_known_http_failure = True
                return client
        else:
            from contextlib import nullcontext
            network = nullcontext()
            factory = client_factory
        workers = _resolve_detection_workers(options, has_custom_client=client_factory is not None)
        memory_order = options.get('memory_order', 'subclass_serial')
        try:
            with network, reference_cache(config, root, groups, profile=options['cache_profile']) as cache_group:
                def detect_group(index, policy):
                    effective = for_detection(config, policy)

                    def run_task(pos, row):
                        binding = dict(run=identity, policy=policy['identity'], task=row['id'])
                        receipt = sealed_receipt(
                            root / 'tasks' / (digest(row['id']) + '.json'),
                            binding,
                            lambda: _inspect(root, effective, row, manifest, factory(effective)),
                        )
                        terminal = receipt['result']
                        if args.stage == 'evolve':
                            terminal = dict(
                                terminal,
                                label=row['label'],
                                source=row.get('source'),
                                category=row.get('canonical_category', row.get('category')),
                                object_id=row.get('object_id'),
                                classification=trajectory_class(
                                    dict(status=terminal['terminal'], final=terminal['final']), row['label']),
                                trajectory=_trace(Path(terminal['episode'])),
                            )
                        return terminal

                    with cache_group(index):
                        items = list(enumerate(groups[index]))
                        settled = _execute_group_tasks(
                            items,
                            run_task,
                            workers=workers,
                            memory_order=memory_order,
                            check_pause=lambda: _control(root),
                            per_subclass=options.get('detection_workers_per_subclass'),
                        )
                    _control(root)
                    return [settled[pos] for pos in range(len(groups[index]))]
                if args.stage == 'evolve':
                    def role_client():
                        _control(root)
                        return factory(config)
                    active = Evolution(root, identity, groups, detect_group, role_client,
                                       options['maintainer_workers'], version_store=store).run(start['identity'])
                    final_policy = export_final_policy(root, identity, len(groups), active, versions=store)
                    memory_component = final_policy['version']['components']['memory']
                    result = dict(status='complete', groups=active['group'], policy=active['policy'],
                                  component_versions=component_versions(store / (active['policy'] + '.json')),
                                  final_policy_identity=final_policy['identity'],
                                  normal_confidence_threshold=memory_component['normal_confidence_threshold'])
                else:
                    results = detect_group(0, start)
                    if args.stage == 'evaluate':
                        from harnessad.assessment.paper import score

                        result = score(args.dataset, groups[0], results, options['pixel_threshold'])
                        result.update(policy=start['identity'], final_policy_identity=evaluation_policy['identity'],
                                      normal_confidence_threshold=config['paper_memory']['normal_confidence_threshold'],
                                      backbone=args.backbone, model=config['api']['model'],
                                      assets={name: digest(asset) for name, asset in config['assets'].items()},
                                      asset_exclusion={
                                          name: {
                                              key: (_public_self_adaptation(value)
                                                    if key == 'self_adaptation' else value)
                                              for key, value in asset.get('provenance', {}).items()
                                              if key in ('excluded_source', 'fold', 'gradient_sources',
                                                         'selection_sources', 'stopping_sources',
                                                         'self_adaptation')
                                          }
                                          for name, asset in config['assets'].items()
                                      },
                                      manifest=manifest, run=identity)
                        write_json(root / 'report.json', result)
                    else:
                        result = dict(status='complete', policy=start['identity'], component_versions=selected,
                                      tasks=results)
        except PauseRequested:
            result = dict(status='paused', run=identity)
        except Exception as exc:
            write_json(root / 'run.json', dict(status='needs_attention', run=identity, failure=type(exc).__name__))
            raise
        write_json(root / 'run.json', {key: value for key, value in result.items() if key != 'tasks'})
        return result

def _prepare_experiment(workflow, spec, output, project, *, live):
    path = output / 'plan.json'
    if path.is_file():
        plan = read_json(path)
        config = plan['config']
        if _uses_detector_consensus(config['assets']) and config.get('_paper_detector_consensus') is not True:
            raise ValueError('Use the original HarnessAD source to resume this earlier two-detector experiment. '
                             'Register a new experiment for the consensus decision rule.')
        return plan
    supplied = spec.get('policy')
    evaluation = workflow == 'evaluate'
    start = read_experiment_policy(supplied, final=evaluation) if supplied else None
    config, options = _config(spec['config'], output, spec['backbone'], workflow, start=start,
        managed=True, base=Path(spec.get('config_base', project)), network=spec.get('network'))
    if evaluation and spec['dataset'] != 'visa-dr':
        from harnessad.assessment.paper import validate_pixel_threshold

        validate_pixel_threshold(options['pixel_threshold'])
    args = SimpleNamespace(stage=workflow, dataset=spec['dataset'], manifest=spec['manifest'])
    _, groups = _inputs(
        args,
        config,
        subclasses_per_group=options.get('subclasses_per_group', SUBCLASSES_PER_GROUP),
        audit_group_size=options.get('audit_group_size', AUDIT_GROUP_SIZE),
    )
    if live:
        _validate_assets(config['assets'], groups, workflow, checked=False)
    elif evaluation:
        sources = {row['source'] for rows in groups for row in rows}
        vfm_assets = [asset for asset in config['assets'].values() if asset.get('family') == 'anomalyvfm']
        if vfm_assets and all('fold' in (asset.get('provenance') or {}) for asset in vfm_assets):
            _validate_exclusion(config['assets'], sources, groups=groups, checked=False)
        else:
            for asset in vfm_assets:
                self_adapt = (asset.get('provenance') or {}).get('self_adaptation')
                if self_adapt is not None:
                    _validate_self_adaptation(self_adapt, groups, checked=False)
    config['_managed_output'] = str(output)
    profiles = None
    if config.get('_paper_detector_consensus'):
        profiles = _seed_detector_profiles(config, spec['config'].get('detector_thresholds', {}))
    initial = initial_experiment_policy(project, output, config['paper_memory']['normal_confidence_threshold'],
        overrides=spec.get('component_versions'), supplied=supplied, final=evaluation, threshold_profiles=profiles)
    schedule = dict(
        detection_workers=_resolve_detection_workers(options, has_custom_client=not live),
        memory_order=options.get('memory_order', 'subclass_serial'),
    )
    if 'detection_workers_per_subclass' in options:
        schedule['detection_workers_per_subclass'] = options['detection_workers_per_subclass']
    plan = dict(config=config, options=options, schedule=schedule, groups=groups, initial_policy=initial,
                dataset=spec['dataset'], backbone=spec['backbone'], manifest=spec['manifest'])
    write_json(path, plan)
    return plan

def _evolution_result(final):
    policy = final['version']
    return dict(status='complete', experiment=final['experiment'], groups=final['completed_groups'],
                policy=policy['identity'], component_versions=policy['component_versions'],
                normal_confidence_threshold=policy['components']['memory']['normal_confidence_threshold'])

def run_experiment(workflow, spec, output, progress, *, client_factory=None):
    from harnessad.models.paper_cache import reference_cache
    from harnessad.workflows.experiments import CACHE_SETTINGS

    output = Path(output).resolve()
    project = Path(spec['project_root']).resolve()
    evolving = workflow == 'evolve'
    result_path = output / {'evolve': 'final_policy.json', 'evaluate': 'report.json', 'detect': 'result.json'}[workflow]
    if result_path.is_file():
        saved = read_json(result_path)
        return _evolution_result(saved) if evolving else saved
    progress.check_pause()
    plan = _prepare_experiment(workflow, spec, output, project, live=client_factory is None)
    config, options, groups = (plan[key] for key in ('config', 'options', 'groups'))
    cache_settings = output / CACHE_SETTINGS
    cache_profile = (read_json(cache_settings)['profile'] if cache_settings.is_file()
                     else options['cache_profile'])
    detection_path = output / 'detection_settings.json'
    if detection_path.is_file():
        limits = read_json(detection_path)
        config = dict(config, max_turns=limits['max_turns'], max_tool_calls=limits['max_tool_calls'])
    transport_path = output / 'transport_settings.json'
    if transport_path.is_file():
        transport = read_json(transport_path)
        validate_transport_settings(transport)
        config = dict(config, api=dict(config['api'], **transport))
    start = plan['initial_policy']
    offsets = [0]
    for rows in groups:
        offsets.append(offsets[-1] + len(rows))
    if 'policy' not in progress.state:
        progress.update(phase='detect', group=0, policy=start['identity'], versions=start['component_versions'],
                        completed=0, next_task=0, total=offsets[-1])

    def task_file(ordinal):
        return output / 'tasks' / f'{ordinal:08d}.json'

    with ExitStack() as resources:
        network = cache_group = None
        network_start = Lock()

        def client(effective):
            nonlocal network
            if client_factory is not None:
                return client_factory(effective)
            with network_start:
                if network is None:
                    from harnessad.execution.network import NetworkLayer
                    from harnessad.transport.preflight import connection_settings
                    from harnessad.transport.streaming import install

                    connection_settings(config['api'])
                    install()
                    layer = NetworkLayer(output, options['network'], identity=spec['name'])
                    network = resources.enter_context(layer.enable_durable_requests(buffer_tasks=True))
            value = network.client(effective)
            value.replay_known_http_failure = True
            return value

        schedule = plan.get('schedule')
        if isinstance(schedule, dict):
            workers = schedule['detection_workers']
            memory_order = schedule['memory_order']
            per_subclass = schedule.get('detection_workers_per_subclass')
        else:
            workers = 1
            memory_order = 'subclass_serial'
            per_subclass = None
        cursor_lock = Lock()

        def detect_group(index, policy):
            nonlocal cache_group
            offset, end = offsets[index:index + 2]
            done_ordinals = {ordinal for ordinal in range(offset + 1, end + 1) if task_file(ordinal).is_file()}
            contiguous_next = max(offset, progress.state['next_task'])
            advanced = False
            while (contiguous_next + 1) in done_ordinals:
                contiguous_next += 1
                advanced = True
            if advanced or (done_ordinals and progress.state.get('completed', 0) < offset + len(done_ordinals)):
                progress.update(completed=offset + len(done_ordinals), next_task=contiguous_next)
            pending_items = [
                (position + 1, groups[index][position - offset])
                for position in range(offset, end)
                if (position + 1) not in done_ordinals
            ]
            if pending_items:
                progress.check_pause()
                if cache_group is None:
                    cache_group = resources.enter_context(reference_cache(
                        config, output, groups, profile=cache_profile, managed=True))
                effective = for_detection(config, policy)

                def run_task(ordinal, row):
                    nonlocal contiguous_next
                    task_config = dict(effective, _managed_task_number=ordinal, _close_unknown_provider=evolving)
                    terminal = _inspect(
                        output, task_config, row, spec['name'], client(task_config), ordinal=ordinal)
                    if evolving:
                        terminal.update(
                            label=row['label'],
                            source=row.get('source'),
                            category=row.get('canonical_category', row.get('category')),
                            object_id=row.get('object_id'),
                            classification=trajectory_class(
                                dict(status=terminal['terminal'], final=terminal['final']), row['label']),
                            trajectory=_trace(Path(terminal['episode'])),
                        )
                    with cursor_lock:
                        write_json(task_file(ordinal), terminal)
                        done_ordinals.add(ordinal)
                        while (contiguous_next + 1) in done_ordinals:
                            contiguous_next += 1
                        progress.update(completed=offset + len(done_ordinals), next_task=contiguous_next)
                    return terminal

                with cache_group(index):
                    _execute_group_tasks(
                        pending_items,
                        run_task,
                        workers=workers,
                        memory_order=memory_order,
                        check_pause=progress.check_pause,
                        per_subclass=per_subclass,
                    )
            return [read_json(task_file(ordinal)) for ordinal in range(offset + 1, end + 1)]

        if evolving:
            def role_client():
                progress.check_pause()
                return client(config)

            active = Evolution(output, spec['name'], groups, detect_group, role_client,
                options['maintainer_workers'], progress=progress, project_root=project,
                detector_consensus=config.get('_paper_detector_consensus', False)).run(start['identity'])
        else:
            results = detect_group(0, start)

    progress.update(phase='score' if workflow == 'evaluate' else 'finalize')
    progress.check_pause()
    if evolving:
        value = dict(protocol=EXPERIMENT_FINAL, status='complete', experiment=spec['name'],
                     completed_groups=active['group'],
                     version=read_experiment_policy(output / 'versions' / f'{active["policy"]}.json'))
        write_json(result_path, value)
        return _evolution_result(value)
    if workflow == 'evaluate':
        from harnessad.assessment.paper import score

        result = score(plan['dataset'], groups[0], results, options['pixel_threshold'])
        result.update(experiment=spec['name'], policy=start['identity'], component_versions=start['component_versions'],
                      source_policy=start.get('source_policy'),
                      normal_confidence_threshold=start['components']['memory']['normal_confidence_threshold'],
                      backbone=plan['backbone'], model=config['api']['model'], manifest=plan['manifest'],
                      assets={name: asset.get('backbone', asset.get('checkpoint'))
                              for name, asset in config['assets'].items()},
                      asset_exclusion={
                          name: {
                              key: (_public_self_adaptation(value) if key == 'self_adaptation' else value)
                              for key, value in asset['provenance'].items()
                          }
                          for name, asset in config['assets'].items()
                          if 'provenance' in asset
                      })
    else:
        result = dict(status='complete', experiment=spec['name'], policy=start['identity'],
                      component_versions=start['component_versions'],
                      source_policy=start.get('source_policy'), tasks=results)
    write_json(result_path, result)
    return result
