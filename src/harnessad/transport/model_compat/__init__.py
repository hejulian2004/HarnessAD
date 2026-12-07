from harnessad.transport.model_compat import (
    deepseek4_1_flash, mimo_v2_6_flash, openai_gpt_6_luna, qwen3_8_flash,
)
from harnessad.transport.preflight import APIConfigurationNotSentError

_MODULES={module.COMPATIBILITY_ID:module for module in (
    deepseek4_1_flash, mimo_v2_6_flash, openai_gpt_6_luna, qwen3_8_flash,
)}
_MODELS={name:module for module in _MODULES.values() if module.VERIFIED for name in module.MODEL_IDS}

def resolve(config):
    if config.get('format')!='responses':
        raise APIConfigurationNotSentError(('format',),reason='responses_format_required_before_send')
    identifier=config.get('model_compatibility')
    module=_MODELS.get(config.get('model')) if identifier is None else _MODULES.get(identifier)
    if module is None or not module.VERIFIED:
        raise APIConfigurationNotSentError(('model_compatibility',),reason='model_compatibility_unverified_before_send')
    if config.get('model') not in module.MODEL_IDS:
        raise APIConfigurationNotSentError(('model','model_compatibility'),reason='model_compatibility_mismatch_before_send')
    return module
