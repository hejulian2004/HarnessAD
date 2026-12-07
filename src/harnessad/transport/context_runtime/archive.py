from contextlib import contextmanager
import gzip
import json
import os
from pathlib import Path
import uuid

from harnessad.core.common import FrozenCodeChanged, digest, encoded
from harnessad.core.managed_runtime import managed
from harnessad.core.task_response_buffer import payload_exists, read_bytes, stage_bytes

def _seal(value):return dict(value,identity=digest(value))

def _read(path):
    value = json.loads(gzip.decompress(read_bytes(path)))
    if managed():
        return value
    if not isinstance(value,dict) or value.get('identity') != digest(
            {key:item for key,item in value.items() if key != 'identity'}):
        raise FrozenCodeChanged('Context checkpoint/archive changed')
    return value

def _verify_summary(reference,seen=None):
    if managed():
        return _read(reference['path'])
    seen=set() if seen is None else seen
    if reference['path'] in seen:raise FrozenCodeChanged('Cyclic context summary provenance')
    seen.add(reference['path']);saved=_read(reference['path'])
    if saved['identity'] != reference['identity']:
        raise FrozenCodeChanged('Context model summary changed')
    for child in saved.get('children',[]):_verify_summary(child,seen)
    seen.remove(reference['path'])
    return saved

def _write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    value=_seal(value)
    if payload_exists(path):
        if managed():
            return _read(path)
        if _read(path)!=value:raise FrozenCodeChanged('Immutable context checkpoint changed')
        return value
    if stage_bytes(path,gzip.compress(encoded(value).encode(),mtime=0)):
        return value
    temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    with temporary.open('wb') as raw:
        with gzip.GzipFile(fileobj=raw,mode='wb',mtime=0) as stream:stream.write(encoded(value).encode())
    os.chmod(temporary,0o600);temporary.replace(path);return value

def _replace(path,value):
    path=Path(path)
    if stage_bytes(path,gzip.compress(encoded(_seal(value)).encode(),mtime=0),replace=True):
        return
    temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.pointer')
    _write(temporary,value);temporary.replace(path)

@contextmanager
def _lock(path):
    import fcntl
    path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    with path.open('a') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX);yield
