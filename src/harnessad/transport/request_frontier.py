from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import re

from harnessad.core.common import FrozenCodeChanged, digest, immutable_json, read_json, sha, write_json

PROTOCOL = 'module_pending_request_v1'
CURRENT = ContextVar('module_pending_request', default=None)
_NATIVE = ContextVar('module_native_attempt', default=None)
_RETRY = ContextVar('module_retry_request', default=None)
_STAGE = ContextVar('module_request_stage', default=None)
_STAGE_PROTOCOL = 'module_stage_pending_request_v1'

def read(path):
    try:
        value = read_json(path)
        if (not isinstance(value, dict)):
            raise ValueError('Invalid receipt seal')
        return value
    except (OSError,ValueError,TypeError) as exc:
        raise FrozenCodeChanged('Module pending request receipt changed') from exc

def write(path, body):
    write_json(path, dict(body, identity=digest(body)))

def reference(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))

@contextmanager
def authorize_request_retry(retry_request_id):
    if not isinstance(retry_request_id, str) or not retry_request_id:
        raise ValueError('A pending request retry ID is required')
    permission = dict(id=retry_request_id, used=False)
    token = _RETRY.set(permission)
    try:
        yield
        if not permission['used']:
            raise FrozenCodeChanged('Selected module did not consume its exact request retry authorization')
    finally:
        _RETRY.reset(token)

@contextmanager
def module_request_stage(stage_path, retry_request_id=None, *, retry_failed=False):
    stage = Path(stage_path).resolve()
    token = _STAGE.set(stage)
    try:
        if retry_request_id is None and retry_failed:
            pending = stage_pending_request(stage)
            if pending is not None and pending.get('retryable') is True:
                retry_request_id = pending['retry_id']
        if retry_request_id is None:
            yield
        else:
            with authorize_request_retry(retry_request_id):
                yield
    finally:
        _STAGE.reset(token)

def stage_active():
    return _STAGE.get() is not None

def _stage_receipt(stage_path):
    stage = Path(stage_path).resolve()
    path = stage / 'pending_request_ref.json'
    if not path.exists() and not path.is_symlink():
        return None
    if path.is_symlink():raise FrozenCodeChanged('Module stage request pointer cannot be a symlink')
    pointer = read(path)
    pending_path = Path(pointer['pending_path'])
    if (pointer.get('protocol') != _STAGE_PROTOCOL or pointer.get('stage') != str(stage) or
            pending_path.name != 'pending_request.json' or pending_path.parent.name != 'runtime' or
            not pending_path.is_relative_to(stage) or pending_path.resolve() != pending_path):
        raise FrozenCodeChanged('Module stage request pointer escaped its current runtime')
    if not pending_path.is_file():
        raise FrozenCodeChanged('Module stage request pointer lost its pending receipt')
    pending = read(pending_path)
    if pending.get('protocol') != PROTOCOL:
        raise FrozenCodeChanged('Module stage request pointer has a different session binding')
    return pending_path,pending

def stage_session(path, binding):
    stage=_STAGE.get()
    if stage is None:return None
    path=Path(path).resolve()
    if not path.is_relative_to(stage):
        raise FrozenCodeChanged('Module pending request escaped its assigned stage')
    previous=_stage_receipt(stage)
    if previous is not None and previous[0] != path:
        raise FrozenCodeChanged('Module stage already belongs to another conversation session')
    body=dict(protocol=_STAGE_PROTOCOL,stage=str(stage),pending_path=str(path),session_binding=binding)
    return stage/'pending_request_ref.json',dict(body,identity=digest(body))

def _durable_link(link):
    if not isinstance(link,dict) or set(link)!={'folder','input_identity','request_id','attempt','retry_id'}:
        raise FrozenCodeChanged('Module pending request has an invalid durable reference')
    folder = Path(link['folder']); attempt = link['attempt']
    if (not folder.is_absolute() or folder.resolve() != folder or folder.parent.name != 'requests' or (folder.parent.parent.name != 'durable_requests') or (not folder.is_dir()) or (not isinstance(attempt, str)) or (not re.fullmatch('[0-9]{6}\\.json', attempt))):
        raise FrozenCodeChanged('Module pending request has an invalid durable reference')
    return folder,attempt

def stage_pending_request(stage_path):
    receipt=_stage_receipt(stage_path)
    if receipt is None:return None
    pending_path,pending=receipt
    link = pending['durable']
    if link is None:
        return dict(ref=reference(pending_path), status='prepared', request_id=pending['request_id'], retry_id=None)
    folder,attempt=_durable_link(link)
    status = 'unknown'; code = None
    failure = folder / 'known_failure' / attempt
    if (folder / 'response.json').is_file():
        status = 'response_available'
    elif (folder / 'not_sent' / attempt).is_file():
        status = 'not_sent'
    elif failure.is_file():
        saved = read(failure)
        if saved.get('status') != 'known_response_error':
            raise FrozenCodeChanged('Module known failure does not bind its current durable request')
        details = saved['details']; code = details.get('provider', details).get('http_status')
        status = 'known_http_failure'
    return dict(ref=reference(pending_path), status=status, request_id=link['request_id'], retry_id=link['retry_id'],
                http_status=code, retryable=status == 'known_http_failure' and type(code) is int and 400 <= code < 600)

def verify_closed_stage_request(stage_path, *, run_root, run_identity):
    from harnessad.transport.durable import PROTOCOL as DURABLE, _normalized
    run=Path(run_root).resolve();stage=Path(stage_path).resolve()
    if not stage.is_relative_to(run):raise FrozenCodeChanged('Module stage escaped its authorized run')
    receipt=_stage_receipt(stage)
    if receipt is None:return None
    pending_path,pending=receipt
    folder,attempt=_durable_link(pending['durable'])
    if folder.parent!=run/'durable_requests/requests':
        raise FrozenCodeChanged('Module pending request belongs to another run')
    runtime=pending_path.parent;session=read(runtime/'input.json')
    pass
    if (type(pending['turn']) is not int or pending['turn']<0 or not isinstance(pending['attempt'],str) or
            not re.fullmatch(r'[0-9]{6}\.json',pending['attempt'])):
        raise FrozenCodeChanged('Module pending logical attempt has an invalid cursor')
    prepared=read(runtime/'prepared'/f"{pending['turn']+1:06d}"/pending['attempt'])
    if prepared.get('request_id') != pending['request_id']:
        raise FrozenCodeChanged('Module pending request lost its logical request binding')
    link=pending['durable']; durable=read(folder/'input.json');binding=durable['binding']
    pass
    native_prepared=read(folder/'prepared'/attempt)
    if (native_prepared.get('request_id') != link['request_id']):
        raise FrozenCodeChanged('Module pending request lost its durable attempt')
    response_path=folder/'response.json'
    if not response_path.is_file() or response_path.is_symlink():
        raise FrozenCodeChanged('Module pending request has no proven closed response')
    response=read(response_path)
    pass
    _normalized(response['response'])
    for name,checksum in response.get('archive_proofs',{}).items():
        path=Path(name)
        if not path.is_relative_to(run) or path.resolve() != path or (not path.is_file()):
            raise FrozenCodeChanged('Module durable response archive proof changed')
    return reference(pending_path)

class PendingRequest:
    def __init__(self, path, owner, *, resume):
        path=Path(path)
        if path.is_symlink():raise FrozenCodeChanged('Module pending request cannot be a symlink')
        self.path = path.resolve()
        self.owner = dict(protocol=PROTOCOL, **owner)
        pointer=stage_session(self.path,self.owner['session_binding'])
        self.link = None
        self.retry = None
        self.permission = _RETRY.get()
        if self.permission is not None and self.permission['used']:
            self.permission = None
        if resume:
            saved = read(self.path)
            if set(saved) != set(self.owner) | {'durable', 'identity'} or any(
                    saved[key] != value for key, value in self.owner.items()):
                raise FrozenCodeChanged('Module pending request belongs to another conversation turn')
            self.link = saved['durable']
            if self.permission is not None:
                if not isinstance(self.link, dict) or self.permission['id'] != self.link.get('retry_id'):
                    raise FrozenCodeChanged('Retry ID does not match the selected module pending request')
                self.retry = self.link
        else:
            if self.permission is not None:
                raise FrozenCodeChanged('Selected module has no pending request matching the retry ID')
            self.save()
        if pointer is not None:
            try:immutable_json(*pointer)
            except (OSError,TypeError,ValueError) as exc:
                raise FrozenCodeChanged('Module stage conversation pointer changed') from exc

    def save(self):
        write(self.path, dict(self.owner, durable=self.link))

    def advance(self, link):
        self.link = link
        self.save()

    def consume_retry(self):
        self.permission['used'] = True
        self.retry = None

@contextmanager
def observe(path, owner, *, resume):
    frontier = PendingRequest(path, owner, resume=resume)
    token = CURRENT.set(frontier)
    try:
        yield
    finally:
        CURRENT.reset(token)

@contextmanager
def native_attempt(path, binding):
    token = _NATIVE.set((path, binding))
    try:
        yield
    finally:
        _NATIVE.reset(token)

def link_archive_attempt(archive, folder, metadata):
    current = _NATIVE.get()
    if current is None:
        return
    path, binding = current
    pass
    write(path, dict(input_identity=digest(binding), request=reference(folder / 'request.json'),
                     folder=metadata['folder'], attempt_id=metadata['attempt_id']))
