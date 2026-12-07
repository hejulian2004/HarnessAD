import os
from urllib.parse import urlsplit

from harnessad.core.common import FrozenCodeChanged
from harnessad.transport.responses import ENDPOINT_SUFFIX, responses_base_path

class APIConfigurationNotSentError(FrozenCodeChanged):
    classification = 'known_not_sent'

    def __init__(self, missing_fields=(), *, reason='api_configuration_missing_before_send'):
        self.missing_fields = tuple(missing_fields)
        self.reason = reason
        detail = ', '.join(self.missing_fields) if self.missing_fields else 'endpoint'
        super().__init__('API configuration rejected before sending any model request: ' + detail)

def connection_settings(config):
    missing = []
    values = []
    for field in ('key_env', 'base_url_env'):
        variable = config.get(field)
        value = os.environ.get(variable, '') if isinstance(variable, str) and variable else ''
        if not value.strip():
            missing.append(field)
        values.append(value)
    if missing:
        raise APIConfigurationNotSentError(missing)
    key, base = values
    try:
        parsed = urlsplit(base)
        port = parsed.port
        base_path = responses_base_path(parsed.path)
        allowed = parsed.scheme == 'https' or (
            parsed.scheme == 'http' and parsed.hostname == '127.0.0.1' and port is not None)
        if not allowed or not parsed.hostname or base != base.strip() or base_path.endswith(ENDPOINT_SUFFIX):
            raise ValueError('Invalid endpoint')
        if parsed.path != base_path:
            base = parsed._replace(path=base_path).geturl()
    except (TypeError, ValueError):
        raise APIConfigurationNotSentError(reason='api_endpoint_invalid_before_send') from None
    return key, base
