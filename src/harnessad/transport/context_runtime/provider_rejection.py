from base64 import b64decode
import json
from pathlib import Path
import re
from urllib.parse import quote

from harnessad.core.managed_runtime import managed
from harnessad.core.task_response_buffer import payload_exists, read_bytes
from harnessad.transport.api_archive import _hash, _slug

_SUMMARY_REQUEST = re.compile(r'context:[0-9a-f]{64}:compact:[0-9]+[abr]*')
_TPM_REJECTION = re.compile(r'Request too large for .+? on tokens per min \(TPM\): '
                            r'Limit ([0-9]+), Requested ([0-9]+)\.')

def _read_json(path):
    return json.loads(read_bytes(path))

def _hard_tpm_rejection(stream):
    if (stream.get('protocol') != 'harnessad_stream_bytes_v1'
            or stream.get('encoding') != 'base64'):
        return None
    raw = b64decode(stream['data'], validate=True)
    if len(raw) != stream.get('bytes'):
        return None
    events = []
    for frame in raw.decode().replace('\r\n', '\n').split('\n\n'):
        data = [line[5:].lstrip(' ') for line in frame.splitlines() if line.startswith('data:')]
        if data:
            events.append(json.loads('\n'.join(data)))
    if (not events or events[-1].get('type') != 'error'
            or events[-1].get('usage') is not None):
        return None
    response_ids = set()
    for event in events[:-1]:
        if event.get('type') not in ('response.created', 'response.in_progress'):
            return None
        response = event.get('response')
        if (not isinstance(response, dict) or response.get('status') != 'in_progress'
                or not isinstance(response.get('id'), str) or not response['id']
                or response.get('usage') is not None or response.get('output') != []):
            return None
        response_ids.add(response.get('id'))
    if len(response_ids) > 1:
        return None
    error = events[-1].get('error')
    if (not isinstance(error, dict) or error.get('type') != 'tokens'
            or error.get('code') != 'rate_limit_exceeded'):
        return None
    match = _TPM_REJECTION.match(error.get('message') or '')
    if not match:
        return None
    limit, requested = map(int, match.groups())
    if 0 < limit < requested:
        return requested, limit
    return None

def audit_summary_tpm_rejection(archive, request_id, scope):
    if (not managed() or archive is None or not _SUMMARY_REQUEST.fullmatch(request_id)
            or scope.get('agent') != 'evolution/audit'
            or scope.get('authority') != 'discovery_learning'):
        return None

    root = Path(archive.root)
    durable = root.parent / 'durable_requests' / 'requests' / ('request-' + quote(request_id, safe=''))
    agent = 'evolution/audit/context_compaction'
    requests = (root / 'agents' / 'evolution' / _slug('audit/context_compaction')
                / _slug(scope['authority']) / _slug(scope.get('instance'))
                / ('request_' + _hash(request_id.encode())[:20]))
    try:
        dispatch = _read_json(durable / 'dispatch.json')
        number = dispatch.get('attempt')
        if (dispatch.get('request_id') != request_id or type(number) is not int or number < 1
                or payload_exists(durable / 'response.json')):
            return None
        attempts = list(requests.glob(f'attempt_{number - 1:03d}_*'))
        if len(attempts) != 1:
            return None
        folder = attempts[0]
        outcome = _read_json(folder / 'outcome.json')
        correlation = _read_json(folder / 'response_correlation.json')
        attempt_id = outcome.get('attempt_id')
        billing_id = outcome.get('billing_id')
        if (not isinstance(attempt_id, str) or folder.name != f'attempt_{number - 1:03d}_{attempt_id}'
                or not isinstance(billing_id, str) or not billing_id.startswith(f'{request_id}:{number - 1}:')
                or outcome.get('request_id') != request_id or outcome.get('attempt') != number - 1
                or outcome.get('agent') != agent or outcome.get('authority') != scope['authority']
                or outcome.get('task_id') != scope.get('task_id') or outcome.get('workflow') != scope.get('workflow')
                or outcome.get('context_operation') != 'compaction'
                or outcome.get('network_dispatch_started') is not True
                or outcome.get('status') != 'remote_stream_error' or outcome.get('usage') is not None
                or correlation.get('attempt_id') != attempt_id or correlation.get('request_id') != request_id
                or correlation.get('http_status') != 200
                or not correlation.get('response_x_request_id')):
            return None
        rejection = _hard_tpm_rejection(_read_json(folder / 'stream.json'))
    except (AttributeError, FileNotFoundError, KeyError, TypeError, ValueError):
        return None
    if rejection is None:
        return None
    requested, limit = rejection
    return dict(attempt=str(folder.relative_to(root)), attempt_id=attempt_id, billing_id=billing_id,
                requested_tokens=requested, limit_tokens=limit)
