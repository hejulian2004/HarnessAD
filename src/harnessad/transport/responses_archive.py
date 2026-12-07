from pathlib import Path
from harnessad.transport.api_archive import materialize
from harnessad.transport.responses import normalize_response

def verify_http(config, request, response, outcome, archive_root):
    if outcome.get('status') != 'http_success':
        raise ValueError('The archived request has no completed HTTP success')
    value = materialize(response['body'], Path(archive_root))
    if 'native_response' in value:
        return value, {}
    return normalize_response(value), {}
