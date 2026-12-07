from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import re
import tempfile
import time
import uuid

from harnessad.core.common import FrozenCodeChanged,digest,encoded,read_json,sha
from harnessad.core.file_integrity import verify_file,IMMUTABLE_FILES
from harnessad.core.managed_runtime import managed
from harnessad.core.task_response_buffer import stage_bytes

PROTOCOL='detector_execution_json_v1'
DIRECTORY='detector_execution'
FIELDS={'protocol','kind','event_id','created_at_ns','scope','episode_ref','episode_identity','value','identity'}
SCOPE_FIELDS={'agent','root','stage_path','task_id','authority','dataset','category','instance'}

def _signature(path):
    stat=Path(path).stat()
    return (os.getpid(),stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns,stat.st_mode)

@lru_cache(maxsize=8192)
def _content_sha(filename,signature):
    return sha(filename)

def _owner(folder,scope):
    folder=Path(folder)
    if managed():
        return {'path': str(folder / 'identity.json'), 'sha256': None}, folder.name
    if (not isinstance(scope,dict) or set(scope)-SCOPE_FIELDS or scope.get('agent')!='detection/inspection' or
            any(not isinstance(scope.get(key),str) or not scope[key] for key in ('root','stage_path','task_id'))):
        raise FrozenCodeChanged('Execution receipt lacks its current host episode scope')
    archive=Path(scope['root'])
    if (not folder.is_absolute() or folder.resolve()!=folder or folder.is_symlink() or
            not archive.is_absolute() or archive.name!='api_requests' or archive.resolve()!=archive or
            str(folder)!=scope['stage_path'] or not folder.is_relative_to(archive.parent) or
            folder.is_relative_to(archive) or folder==archive.parent):
        raise FrozenCodeChanged('Execution receipt escaped its owning run')
    identity = folder / 'identity.json'
    if identity.is_symlink() or not identity.is_file():
        raise FrozenCodeChanged('Execution receipt has no current registered episode')
    from harnessad.core.artifact_paths import read_resource_layout

    value = read_json(identity)
    layout = read_resource_layout(folder)
    if (not isinstance(value, dict) or value.get('sample_id') != scope['task_id']
            or layout['owner_kind'] != 'campaign' or Path(layout['run_root']) != archive.parent
            or layout['task_id'] != scope['task_id'] or layout['episode_identity'] != digest(value)):
        raise FrozenCodeChanged('Execution receipt belongs to another task')
    return dict(path=str(identity),sha256=_content_sha(str(identity),_signature(identity))),digest(value)

def append_execution_event(folder,value,scope):
    if not isinstance(value,dict):raise ValueError('Execution telemetry must be a JSON object')
    folder=Path(folder);scope={key:deepcopy(item) for key,item in scope.items() if key in SCOPE_FIELDS}
    reference,episode_identity=_owner(folder,scope)
    directory=folder/DIRECTORY
    if directory.is_symlink():raise FrozenCodeChanged('Execution receipt directory cannot be a symlink')
    event_id=uuid.uuid4().hex;stamp=time.time_ns()
    body=dict(protocol=PROTOCOL,kind='detector_execution',event_id=event_id,created_at_ns=stamp,
        scope=scope,episode_ref=reference,episode_identity=episode_identity,value=deepcopy(value))
    body['identity'] = event_id if managed() else digest(body)
    payload=(encoded(body)+'\n').encode('utf-8')
    path=directory/(f'{stamp:020d}_'+event_id+'.json')
    if stage_bytes(path, payload):
        return dict(path=str(path), sha256=None if managed() else sha256(payload).hexdigest())
    directory.mkdir(exist_ok=True)
    descriptor,temporary=tempfile.mkstemp(prefix='.staging-',dir=directory)
    try:
        with os.fdopen(descriptor,'wb') as stream:
            stream.write(payload);stream.flush();os.fsync(stream.fileno())
        try:os.link(temporary,path)
        except FileExistsError as exc:raise FrozenCodeChanged('Execution receipt identity was already written') from exc
        parent=os.open(directory,os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(parent)
        finally:os.close(parent)
    finally:
        if os.path.exists(temporary):os.unlink(temporary)
    return dict(path=str(path),sha256=None if managed() else sha(path))

def execution_events(folder,*,expected_refs=None):
    folder=Path(folder).resolve();directory=folder/DIRECTORY
    if directory.is_symlink():raise FrozenCodeChanged('Execution receipt directory cannot be a symlink')
    paths=sorted(directory.glob('*.json')) if directory.exists() else []
    if expected_refs is not None:
        if (not isinstance(expected_refs,dict) or set(expected_refs)!={str(path) for path in paths} or
                any(not isinstance(key,str) or not isinstance(value,str) for key,value in expected_refs.items())):
            raise FrozenCodeChanged('Sealed execution receipt membership changed')
    results=[]
    for path in paths:
        if path.is_symlink() or not path.is_file():raise FrozenCodeChanged('Execution receipt must be a regular file')
        value=read_json(path)
        if managed():
            results.append(dict(kind='detector_execution', value=value['value'],
                                receipt_ref=dict(path=str(path), sha256=None)))
            continue
        if (not isinstance(value, dict) or set(value) != FIELDS or value.get('protocol') != PROTOCOL or (value.get('kind') != 'detector_execution') or (not isinstance(value.get('value'), dict)) or (type(value.get('created_at_ns')) is not int) or (value['created_at_ns'] < 0) or (not isinstance(value.get('event_id'), str)) or (not re.fullmatch('[0-9a-f]{32}', value['event_id'])) or (path.name != f"{value['created_at_ns']:020d}_{value['event_id']}.json")):
            raise FrozenCodeChanged('Execution receipt schema or seal changed')
        reference,episode_identity=_owner(folder,value['scope'])
        if (value['episode_ref'] != reference or value['episode_identity'] != episode_identity
                or value['identity'] != digest({key: item for key, item in value.items() if key != 'identity'})):
            raise FrozenCodeChanged('Execution receipt episode identity changed')
        if expected_refs is not None:
            checksum=verify_file(path,expected_refs[str(path)],cache=IMMUTABLE_FILES)
        else:checksum=_content_sha(str(path),_signature(path))
        results.append(dict(kind='detector_execution',value=deepcopy(value['value']),
            receipt_ref=dict(path=str(path),sha256=checksum)))
    return results

def execution_event_refs(folder):
    return {event['receipt_ref']['path']:event['receipt_ref']['sha256'] for event in execution_events(folder)}
