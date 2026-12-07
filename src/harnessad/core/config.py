from copy import deepcopy
import math
import os
from pathlib import Path
import threading
from dotenv import dotenv_values
from harnessad.core.common import HARNESS_ROOT, read_json, resolve

ENV_DIR = HARNESS_ROOT
_ENV_LOCK = threading.RLock()
_ENV_OWNED = {}
API_PROXY_ENV = 'HARNESS_API_USE_PROXY'
MODEL_ENV_FIELDS = frozenset(('model', 'format', 'model_compatibility', 'reasoning_effort', 'thinking',
    'input_cny_per_million', 'output_cny_per_million', 'cached_input_cny_per_million'))
MODEL_ENV_VARIABLES = frozenset(('HARNESS_API_MODEL','HARNESS_API_FORMAT','HARNESS_API_COMPATIBILITY','HARNESS_API_CONTEXT_WINDOW',
    'HARNESS_API_REASONING_EFFORT','HARNESS_API_THINKING','HARNESS_API_INPUT_CNY_PER_MILLION',
    'HARNESS_API_OUTPUT_CNY_PER_MILLION','HARNESS_API_CACHED_INPUT_CNY_PER_MILLION'))
REMOVED_FEATURES = frozenset({
    'knowledge', 'conflict_memory', 'visual_memory', 'text_memory', 'rag',
    'text_rag', 'image_rag', 'rag_ablation', 'retrieval_pipeline', 'research',
    'experience_policy', 'experience_exposure', 'rsi_knowledge_store',
    'rsi_experience_store', 'task_experience',
})

def reject_removed_features(config):
    if 'spatial' in config:
        raise ValueError('Removed automatic heatmap region configuration: spatial')
    removed = sorted(REMOVED_FEATURES.intersection(config))
    if removed:
        raise ValueError('Removed knowledge/experience retrieval configuration: ' + ', '.join(removed))
    from harnessad.inspection.routing import validate_assets
    validate_assets(config.get('assets',{}))

def campaign_settings(config, *, task_window=None):
    if 'campaign' not in config:
        return None
    value=config['campaign']
    fields={'subclasses_per_group','base_subclass_concurrency'}
    if not isinstance(value,dict) or set(value)!=fields:
        raise ValueError('Campaign requires subclasses_per_group and base_subclass_concurrency')
    if any(type(value[key]) is not int or value[key]<1 for key in fields):
        raise ValueError('Campaign group sizes and concurrency must be positive integers')
    if task_window is None:
        task_window=(config.get('network') or {}).get('task_window',96)
    if type(task_window) is not int or task_window<1:
        raise ValueError('Grouped campaign requires a positive integer task window')
    if value['subclasses_per_group']*value['base_subclass_concurrency']>task_window:
        raise ValueError('Grouped detection capacity exceeds the host task window')
    return deepcopy(value)

def environment_path(config):
    name = config.get('env_file')
    if not isinstance(name, str) or not name or name != name.strip():
        raise ValueError('env_file must be a package-local dotenv filename')
    path = Path(name)
    if path.is_absolute() or len(path.parts) != 1 or not (name == '.env' or name.startswith('.env.')):
        raise ValueError('env_file must name one dotenv file inside the Harness package')
    path = Path(ENV_DIR) / name
    if path.is_symlink() or not path.is_file() or path.resolve().parent != Path(ENV_DIR).resolve():
        raise ValueError('Configured env_file is missing or is not a regular package-local file')
    return path

def _proxy_enabled(value):
    setting = (value or '').strip().casefold()
    if setting not in ('', 'false', 'true'):
        raise ValueError(API_PROXY_ENV + ' must be true or false')
    return setting == 'true'

def api_proxy_enabled():
    with _ENV_LOCK:
        return _proxy_enabled(_ENV_OWNED.get(API_PROXY_ENV))

def load_environment(config=None, *, env_path=None):
    if config is None:
        config = read_json(HARNESS_ROOT / 'configs/default.json')
    path = environment_path(config) if env_path is None else Path(env_path)
    if env_path is not None and not path.is_file():
        raise ValueError('Configured env_file is missing or is not a regular file')
    values = dotenv_values(path, interpolate=False)
    _proxy_enabled(values.get(API_PROXY_ENV))
    with _ENV_LOCK:
        connection = {config.get('api',{}).get(field) for field in ('key_env','base_url_env')}
        controlled = set(_ENV_OWNED) | set(MODEL_ENV_VARIABLES) | {API_PROXY_ENV} | {key for key in connection if isinstance(key,str)}
        for key in controlled:
            if values.get(key) is None:
                os.environ.pop(key, None)
        next_owned = {}
        for key, value in values.items():
            if value is None:
                continue
            if os.environ.get(key) != value:
                os.environ[key] = value
            next_owned[key] = value
        _ENV_OWNED.clear()
        _ENV_OWNED.update(next_owned)
    return dict(values)

def apply_environment_overrides(value, *, env_path=None):
    environment = load_environment(value, env_path=env_path)
    if value['api'].get('model_env') != 'HARNESS_API_MODEL':
        raise ValueError('model_env must be HARNESS_API_MODEL; credentials cannot be model settings')
    model = (environment.get('HARNESS_API_MODEL') or '').strip()
    if not model:
        raise ValueError(value['api']['model_env'] + ' must specify the model in the selected environment')
    value['api']['model'] = model
    if model in ('deepseek-v4.1-flash', 'deepseek-flash'):
        value['api']['temperature'] = None
        value['api']['max_tokens'] = None
    api_format = (environment.get('HARNESS_API_FORMAT') or 'responses').strip()
    if api_format != 'responses':
        raise ValueError('HARNESS_API_FORMAT must be responses for the current runtime')
    value['api']['format'] = api_format
    value['api']['model_compatibility'] = (environment.get('HARNESS_API_COMPATIBILITY') or '').strip() or None
    variable = 'HARNESS_API_CONTEXT_WINDOW'
    raw = (environment.get(variable) or '').strip()
    if raw:
        try:
            window = int(raw)
        except ValueError:
            raise ValueError(variable + ' must be an integer >=512') from None
        if window < 512:
            raise ValueError(variable + ' must be an integer >=512')
        value['context_management']['model_context_window'] = window
    else:
        value['context_management'].pop('model_context_window', None)
    for key, variable in (
        ('input_cny_per_million', 'HARNESS_API_INPUT_CNY_PER_MILLION'),
        ('output_cny_per_million', 'HARNESS_API_OUTPUT_CNY_PER_MILLION'),
        ('cached_input_cny_per_million', 'HARNESS_API_CACHED_INPUT_CNY_PER_MILLION'),
    ):
        raw = (environment.get(variable) or '').strip()
        price = None
        if raw:
            try:
                price = float(raw)
            except ValueError:
                raise ValueError(variable + ' must be a nonnegative finite number') from None
            if not math.isfinite(price) or price < 0:
                raise ValueError(variable + ' must be a nonnegative finite number')
        value['api'][key] = price
    effort = (environment.get('HARNESS_API_REASONING_EFFORT') or '').strip()
    value['api']['reasoning_effort'] = effort or None
    thinking = (environment.get('HARNESS_API_THINKING') or '').strip()
    value['api']['thinking'] = dict(type=thinking) if thinking else None
    validate_optional_api(value['api'])
    return value

def validate_optional_api(api):
    if set(api.get('extra_body', {})).intersection(('reasoning_effort', 'thinking')):
        raise ValueError('Thinking controls must use the selected environment, not extra_body')
    effort = api.get('reasoning_effort')
    if effort is not None and effort not in ('none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max', 'ultra'):
        raise ValueError('reasoning_effort must be null or a supported effort name')
    thinking = api.get('thinking')
    if thinking is not None and (not isinstance(thinking, dict) or set(thinking) != {'type'} or
            thinking['type'] not in ('enabled', 'disabled')):
        raise ValueError('thinking must be null or an enabled/disabled type object')
    if effort is not None and thinking is not None:
        raise ValueError('Configure reasoning_effort or thinking, not both')
    for key in ('input_cny_per_million', 'output_cny_per_million', 'cached_input_cny_per_million'):
        price = api.get(key)
        if price is not None and (type(price) not in (int, float) or not math.isfinite(price) or price < 0):
            raise ValueError('API prices must be nonnegative finite numbers')

def load_runtime_environment(config):
    try:
        load_environment(config)
    except ValueError:
        from harnessad.transport.preflight import APIConfigurationNotSentError
        raise APIConfigurationNotSentError(('env_file',), reason='environment_file_invalid_before_send') from None
    from harnessad.transport.preflight import connection_settings
    connection_settings(config['api'])
    from harnessad.transport.model_compat import resolve as resolve_model_compatibility
    resolve_model_compatibility(config['api'])

def load_config(path=None):
    default = HARNESS_ROOT / 'configs/default.json'
    value = read_json(default)
    value['context_management'] = read_json(HARNESS_ROOT / 'configs/context.json')
    def merge(target, changes):
        for key, item in changes.items():
            if isinstance(item, dict) and isinstance(target.get(key), dict):
                merge(target[key], item)
            else:
                target[key] = deepcopy(item)
    if path:
        overlay = read_json(path)
        if 'use_proxy' in overlay.get('api', {}):
            raise ValueError(API_PROXY_ENV + ' must be configured in the selected environment')
        if MODEL_ENV_FIELDS.intersection(overlay.get('api', {})) or 'model_context_window' in overlay.get('context_management', {}):
            raise ValueError('Model, context window, thinking and token prices must be configured in the selected environment')
        merge(value, overlay)
    apply_environment_overrides(value)
    from harnessad.transport.context import settings as context_settings
    value['context_management'] = context_settings(value)
    reject_removed_features(value)
    campaign_settings(value)
    if value.get('assets_file'):
        registry = read_json(resolve(value['assets_file']))
        value['assets'] = {**registry['assets'],**value['assets']}
    from harnessad.inspection.routing import validate_assets
    validate_assets(value.get('assets',{}))
    if value['protocol'] not in ('strict', 'adaptation'):
        raise ValueError('Unknown data protocol')
    for field,minimum in (('max_turns',1),('max_tool_calls',0)):
        limit=value[field]
        if limit is not None and (type(limit) is not int or limit<minimum):
            raise ValueError('Invalid execution budget')
    from harnessad.inspection.detection_budget import validate_config as validate_detection_budget
    if value.get('detection_budget') is not None:
        validate_detection_budget(value['detection_budget'])
    budget=value['budget']
    if budget.get('limit_cny') is None and not (budget.get('allow_unpriced_campaign') is True and budget.get('unpriced_authorization')):
        raise ValueError('Unlimited cost mode requires recorded user authorization')
    for key in ('max_tokens','reservation_output_tokens'):
        limit=value['api'].get(key)
        if limit is not None and (type(limit) is not int or limit<1):
            raise ValueError('API output limits must be positive integers or null')
    if value['protocol'] == 'strict' and not value['target_categories']:
        raise ValueError('Strict protocol requires an explicit target-category blacklist')
    policy = resolve(value['policy_dir'])
    if not policy.is_dir():
        raise ValueError('Missing policy workspace')
    value['policy_dir'] = str(policy)
    from harnessad.models.online_memory import settings as online_settings
    online_settings(value)
    if value.get('decision') is not None:
        from harnessad.inspection.decision import validate as validate_decision
        validate_decision(value['decision'])
    return value
