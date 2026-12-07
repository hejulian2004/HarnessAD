from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
from pathlib import Path
import re
import unicodedata

from harnessad.core.common import read_json, write_json
from harnessad.core.managed_runtime import PauseRequested, scope
from harnessad.layout import PACKAGE_ROOT

WORKFLOWS = {
    'evolve': 'train',
    'evaluate': 'test',
    'detect': 'test',
    'vfm-export': 'train',
    'vfm-train': 'train',
}
NAME = re.compile(r'[a-z0-9][a-z0-9-]{0,95}')
PAPER = {'evolve', 'evaluate', 'detect'}
CACHE_SETTINGS = 'cache_settings.json'

def project_root(root=None):
    if root is not None:
        return Path(root).expanduser().resolve()
    checkout = PACKAGE_ROOT.parents[1]
    return checkout if (checkout / 'src' / 'harnessad').resolve() == PACKAGE_ROOT else Path.cwd().resolve()

def _now():
    return datetime.now(timezone.utc)

def _stamp():
    return _now().isoformat(timespec='seconds')

def _slug(value, length):
    ascii_text = unicodedata.normalize('NFKD', str(value)).encode('ascii', 'ignore').decode()
    return re.sub(r'[^a-z0-9]+', '-', ascii_text.lower()).strip('-')[:length].rstrip('-') or 'custom'

def _path(value, parent):
    return str((parent / Path(value).expanduser()).resolve())

def _config(value, parent):
    if isinstance(value, str):
        path = Path(_path(value, parent))
        value, parent = read_json(path), path.parent
    if not isinstance(value, dict):
        raise ValueError('An experiment config must be a JSON object or its filename')
    config = dict(value)
    profile = config.get('cache_profile')
    if isinstance(profile, str):
        file = Path(_path(profile, parent))
        profile, parent = read_json(file), file.parent
    if isinstance(profile, dict):
        profile = dict(profile)
        if profile.get('reference_mirror'):
            profile['reference_mirror'] = _path(profile['reference_mirror'], parent)
        config['cache_profile'] = profile
    return config

def _specification(path):
    path = Path(path).expanduser().resolve()
    value = read_json(path)
    if not isinstance(value, dict) or value.get('workflow') not in WORKFLOWS:
        raise ValueError('Set workflow to evolve, evaluate, detect, vfm-export, or vfm-train')
    spec = dict(value)
    workflow = spec['workflow']
    spec['mode'] = WORKFLOWS[workflow]
    if not isinstance(spec.get('dataset'), str) or not spec['dataset'].strip():
        raise ValueError('Set the experiment dataset name')
    if workflow in PAPER:
        from harnessad.execution.network import NetworkConfig
        from harnessad.workflows.paper import BACKBONES, DATASETS

        backbone = spec.setdefault('backbone', 'deepseek')
        if backbone not in BACKBONES:
            raise ValueError(f'Unknown backbone {backbone}')
        config = _config(spec.get('config'), path.parent)
        network = NetworkConfig.from_dict(spec.get('network', config.pop('network', None)))
        spec['config'] = config
        spec['base_model'] = config.get('api', {}).get('model', BACKBONES[backbone]['model'])
        paths = ['manifest']
        if 'env_file' in spec:
            paths.append('env_file')
        if workflow == 'evaluate' and spec['dataset'] not in DATASETS:
            raise ValueError(f"Unsupported evaluation dataset {spec['dataset']}")
        if workflow == 'evaluate' or spec.get('policy'):
            paths.append('policy')
        spec['network'] = network.as_dict()
        band = 'api429' if network.mode == 'until_429' else f'api{network.max_inflight}'
    else:
        spec.setdefault('base_model', 'anomalyvfm')
        spec['network'] = None
        paths = ['store'] if workflow == 'vfm-export' else ['snapshot', 'asset']
        steps = spec.get('steps')
        if workflow == 'vfm-train' and (type(steps) is not int or steps < 1):
            raise ValueError('Set a positive VFM steps count')
        band = 'local' if workflow == 'vfm-export' else f'steps{steps}'
    for key in paths:
        if not isinstance(spec.get(key), str) or not spec[key]:
            raise ValueError(f'Set the experiment {key} path')
        spec[key] = _path(spec[key], path.parent)
    spec.setdefault('note', '')
    return spec, band

def register(root, file):
    spec, band = _specification(file)
    directory = root / 'experiment'
    directory.mkdir(parents=True, exist_ok=True)
    now = _now()
    stem = '-'.join((_slug(spec['workflow'], 12), _slug(spec['dataset'], 22),
                     _slug(spec['base_model'], 23), _slug(band, 10)))
    when = now.strftime('%Y%m%dt%H%M%Sz')
    sequence = 0
    while True:
        suffix = f'-{when}' + (f'-{sequence:02d}' if sequence else '')
        name = stem[:96 - len(suffix)].rstrip('-') + suffix
        try:
            (directory / name).mkdir()
        except FileExistsError:
            sequence += 1
            continue
        break
    spec.update(name=name, registered_at=now.isoformat(timespec='seconds'), first_started_at=None)
    write_json(directory / name / 'experiment.json', spec)
    return dict(name=name, status='registered', output=str(root / 'output' / spec['mode'] / name))

def _locate(root, name, workflow=None):
    if not NAME.fullmatch(name):
        raise ValueError('Use the registered experiment name')
    config = root / 'experiment' / name / 'experiment.json'
    spec = read_json(config)
    stage = spec['workflow']
    if workflow is not None and workflow != stage:
        raise ValueError(f'Experiment {name} uses {stage}')
    return config, spec, root / 'output' / WORKFLOWS[stage] / name

@contextmanager
def _controller(output, *, create=False):
    if create:
        output.mkdir(parents=True, exist_ok=True)
    path = output / '.controller.lock'
    if not create and not path.is_file():
        yield True
        return
    with path.open('a') as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            try:
                yield True
            finally:
                fcntl.flock(file, fcntl.LOCK_UN)

class Progress:
    def __init__(self, output):
        self.output = output
        self.path = output / 'progress.json'
        self.pause_flag = output / 'pause.requested'
        self.state = read_json(self.path) if self.path.is_file() else {}

    def update(self, **fields):
        state = dict(self.state, **fields)
        write_json(self.path, state)
        self.state = state

    def check_pause(self):
        if self.pause_flag.exists():
            raise PauseRequested('Pause reached at task boundary')

def status(root, name, *, pause=False):
    _, spec, output = _locate(root, name)
    with _controller(output) as idle:
        progress = Progress(output)
        state = dict(progress.state)
        current = state.get('status', 'registered')
        if idle and current == 'running':
            current = 'interrupted'
        if not idle and current != 'complete':
            if pause:
                write_json(progress.pause_flag, {'requested_at': _stamp()})
            current = 'pausing' if progress.pause_flag.exists() else 'running'
    state.update(name=name, workflow=spec['workflow'], mode=WORKFLOWS[spec['workflow']],
                 output=str(output), status=current, first_started_at=spec['first_started_at'])
    cache = output / CACHE_SETTINGS
    if cache.is_file():
        state['cache_profile'] = read_json(cache)['profile']
    return state

def run(root, name, *, workflow=None, client_factory=None, transport=None, unlimited_detection=False,
        cache_profile=None):
    path, spec, output = _locate(root, name, workflow)
    if unlimited_detection and spec['workflow'] not in PAPER:
        raise ValueError('Unlimited Detection requires a Detection, Evaluation, or Evolution experiment')
    if cache_profile is not None and spec['workflow'] not in PAPER:
        raise ValueError('Reference caching requires a Detection, Evaluation, or Evolution experiment')
    if transport:
        if spec['workflow'] not in PAPER:
            raise ValueError('Transport options require a Detection, Evaluation, or Evolution experiment')
        from harnessad.workflows.paper import validate_transport_settings

        validate_transport_settings(transport)
    with _controller(output, create=True) as available:
        if not available:
            raise ValueError(f'Experiment {name} is already running')
        progress = Progress(output)
        terminal = output / 'experiment_result.json'
        if terminal.is_file():
            result = read_json(terminal)
            if progress.state.get('status') != 'complete':
                progress.update(status='complete', phase='complete')
            return result
        if transport:
            settings_path = output / 'transport_settings.json'
            previous = read_json(settings_path) if settings_path.is_file() else {}
            write_json(settings_path, dict(previous, **transport))
        if unlimited_detection:
            write_json(output / 'detection_settings.json', dict(max_turns=None, max_tool_calls=None))
        if cache_profile is not None:
            from harnessad.models.paper_cache import load_cache_profile

            profile = load_cache_profile(cache_profile)
            write_json(output / CACHE_SETTINGS, dict(profile=profile))
        saved = output / 'experiment_settings.json'
        if saved.is_file():
            spec = read_json(saved)
        else:
            spec = dict(spec, project_root=str(root), first_started_at=spec['first_started_at'] or _stamp())
            if spec['workflow'] in PAPER:
                spec['config'] = dict(spec['config'], network=spec['network'])
            write_json(saved, spec)
        latest = read_json(path)
        if not latest['first_started_at']:
            write_json(path, dict(latest, first_started_at=spec['first_started_at']))
        progress.pause_flag.unlink(missing_ok=True)
        progress.update(status='running', failure=None)
        workflow = spec['workflow']
        try:
            with scope():
                if workflow in PAPER:
                    from harnessad.workflows import paper

                    if client_factory is None and spec.get('env_file'):
                        from harnessad.core.config import load_environment

                        defaults = read_json(PACKAGE_ROOT / 'configs' / 'default.json')['api']
                        api = dict(defaults, **spec['config'].get('api', {}))
                        load_environment({'api': api}, env_path=spec['env_file'])
                    result = paper.run_experiment(workflow, spec, output, progress, client_factory=client_factory)
                else:
                    from harnessad.models import vfm_adapt
                    result = vfm_adapt.run_experiment(workflow, spec, output, progress)
        except PauseRequested:
            progress.update(status='paused')
            return dict(progress.state, name=name, output=str(output))
        except Exception as exc:
            progress.update(status='needs_attention', failure=str(exc))
            raise
        result = dict(result, status='complete', name=name, output=str(output))
        write_json(terminal, result)
        progress.update(status='complete', phase='complete')
        return result
