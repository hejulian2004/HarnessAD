from copy import deepcopy

from harnessad.core.prompt_templates import load_prompt

FIELDS = {'guidance', 'crop_size', 'minimum_crop'}
LIMIT_FIELDS = {'crop_size_min', 'crop_size_max', 'minimum_crop_min'}

def validate(value):
    if not isinstance(value, dict) or set(value) != FIELDS:
        raise ValueError('Invalid reference construction policy')
    if not isinstance(value['guidance'], str) or len(value['guidance']) > 8000:
        raise ValueError('Reference construction guidance must be at most 8000 characters')
    from harnessad.core.prompt_language import english
    english(value['guidance'], 'Reference construction guidance')
    for field in ('crop_size', 'minimum_crop'):
        if type(value[field]) is not int or not 1 <= value[field] <= 512:
            raise ValueError('Reference construction sizes must be integers from 1 through 512')
    if value['minimum_crop'] > value['crop_size']:
        raise ValueError('Reference construction minimum crop exceeds crop size')
    return value

def limits(config):
    options = config.get('online_reference_bank', {})
    value = options.get('construction_limits', dict(crop_size_min=options.get('crop_size', 128),
        crop_size_max=512, minimum_crop_min=options.get('minimum_crop', 14)))
    if not isinstance(value, dict) or set(value) != LIMIT_FIELDS:
        raise ValueError('Invalid reference construction host limits')
    if any(type(n) is not int or not 1 <= n <= 512 for n in value.values()):
        raise ValueError('Reference construction host limits must be integers from 1 through 512')
    if max(value['crop_size_min'], value['minimum_crop_min']) > value['crop_size_max']:
        raise ValueError('Reference construction host bounds are inconsistent')
    return deepcopy(value)

def validate_bounds(value, config):
    validate(value)
    bounds = limits(config)
    if not bounds['crop_size_min'] <= value['crop_size'] <= bounds['crop_size_max']:
        raise ValueError('Reference construction crop size exceeds fixed host limits')
    if value['minimum_crop'] < bounds['minimum_crop_min']:
        raise ValueError('Reference construction minimum crop is below the fixed host limit')
    return value

def policy(config):
    from harnessad.inspection.decision import policy as decision_policy
    options = config.get('online_reference_bank', {})
    default = dict(guidance='', crop_size=options.get('crop_size', 128),
        minimum_crop=options.get('minimum_crop', 14))
    value = deepcopy(decision_policy(config).get('reference_construction', default))
    return validate_bounds(value, config)

def instructions(config):
    value = policy(config)
    text = load_prompt('reference/construction.txt').format(
        crop_size=value['crop_size'], minimum_crop=value['minimum_crop'])
    if value['guidance']:
        text += '\n' + load_prompt('reference/construction_guidance.txt').format(guidance=value['guidance'])
    return text

def version_provenance(config, *, component_version=None):
    from harnessad.core.common import digest
    from harnessad.inspection.decision import policy as decision_policy
    version=config.get('_active_component_version') if component_version is None else component_version
    if version is not None and (not isinstance(version,str) or not version.strip()):
        raise ValueError('Reference provenance component version must be an identity string')
    return dict(protocol='reference_version_provenance_v1',component_version=version,
        effective_config_identity=digest(config),decision_policy_identity=digest(decision_policy(config)),
        construction_policy_identity=digest(policy(config)))
