from contextlib import contextmanager
from copy import deepcopy
from functools import lru_cache
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import threading

from harnessad.core.common import FrozenCodeChanged,digest,encoded,immutable_json,sha

PROTOCOL='request_attempt_json_index_v1'
SNAPSHOT_PROTOCOL='request_attempt_json_snapshot_v1'
_WRITE_LOCK=threading.Lock()
_LOG_CACHE={}
_FIELDS={'protocol','event_id','attempt_id','phase','record','metadata','identity'}
_CHANGING={'status','finished_at','network_dispatch_started'}

def _root(root):
    return Path(root).resolve()

def _owned(root,path):
    path=Path(path)
    if not path.is_absolute():path=root/path
    if '..' in path.parts or not path.is_relative_to(root):raise FrozenCodeChanged('JSON request index path escaped its archive')
    for parent in (path,*path.parents):
        if not parent.is_relative_to(root):break
        if parent.is_symlink():raise FrozenCodeChanged('JSON request index cannot follow archive symlinks')
    return path

@lru_cache(maxsize=4096)
def _record_fields(filename,signature):
    raw=Path(filename).read_bytes()
    try:
        value=json.loads(raw)
        if not isinstance(value,dict):
            raise ValueError('Native record must be a JSON object')
    except (ValueError,UnicodeError,TypeError) as exc:raise FrozenCodeChanged('Native request JSON checksum changed') from exc
    fields={'metadata':value.get('metadata')} if Path(filename).name=='request.json' else value
    return hashlib.sha256(raw).hexdigest(),fields

def _fields(path):
    stat=path.stat();signature=(stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns)
    return _record_fields(str(path),signature)

def _record(path):return _fields(path)[1]

def _metadata(root,value):
    if (not isinstance(value,dict) or any(not isinstance(value.get(key),str) or not value[key]
            for key in ('attempt_id','request_id','service','agent','authority','status','folder'))):
        raise FrozenCodeChanged('JSON request index requires current attempt metadata')
    relative=Path(value['folder'])
    from harnessad.transport.api_archive import _slug
    family,_,function=value['agent'].partition('/')
    prefix=('agents',_slug(family),_slug(function or 'default'),_slug(value['authority']),_slug(value.get('instance')))
    if relative.is_absolute() or len(relative.parts)<6 or relative.parts[:5]!=prefix:
        raise FrozenCodeChanged('JSON request attempt is outside its registered archive folders')
    folder=_owned(root,relative)
    if value['folder']!=str(relative) or str(relative)!=str(folder.relative_to(root)):
        raise FrozenCodeChanged('JSON request attempt folder is not canonical')
    return folder

def _attempt(root,path):
    request=_record(path);meta=request.get('metadata');folder=_metadata(root,meta)
    if path!=folder/'request.json' or meta['status']!='prepared':
        raise FrozenCodeChanged('Native request metadata belongs to another attempt')
    outcome=folder/'outcome.json'
    if not outcome.exists():return deepcopy(meta)
    value=_record(outcome);latest={k:v for k,v in value.items() if k!='record_sha256'}
    _metadata(root,latest)
    if latest['status']=='prepared' or any(latest.get(key)!=item for key,item in meta.items() if key not in _CHANGING):
        raise FrozenCodeChanged('Native outcome changed its request ownership or execution identity')
    return deepcopy(latest)

def _native(root,authority=None,*,exclude=None,indexed=None):
    result={}
    if not root.exists():return result
    for path in sorted(root.glob('agents/**/request.json')):
        if authority is not None:
            parts=path.relative_to(root).parts
            if len(parts)<5 or parts[3]!=authority:continue
        if exclude is not None:
            known=(indexed or {}).get(str(path.parent.relative_to(root)))
            if known is None:raise FrozenCodeChanged('Role-filtered request reads require verified host index metadata before opening bodies')
            if exclude(known):continue
        path=_owned(root,path);meta=_attempt(root,path);key=meta['attempt_id']
        if authority is not None and meta['authority']!=authority:
            raise FrozenCodeChanged('Native request authority disagrees with its archive namespace')
        if key in result:raise FrozenCodeChanged('Duplicate native request attempt identity')
        result[key]=meta
    return result

def _segments(root):
    folder=_owned(root,root/'index')
    if not folder.exists():return []
    paths=sorted(folder.glob('*.jsonl'))
    for number,path in enumerate(paths,1):
        _owned(root,path)
        if not re.fullmatch(r'[0-9]{8}\.jsonl',path.name) or int(path.stem)!=number:
            raise FrozenCodeChanged('JSON request index segment sequence changed')
    return paths

def _event(root,event,*,verify_native=True):
    if (not isinstance(event, dict) or set(event) != _FIELDS or event.get('protocol') != PROTOCOL or (event.get('phase') not in ('request', 'outcome'))):
        raise FrozenCodeChanged('JSON request index event checksum or schema changed')
    meta=event['metadata'];folder=_metadata(root,meta);reference=event['record']
    if (event['phase']=='request')!=(meta['status']=='prepared'):
        raise FrozenCodeChanged('JSON request index phase disagrees with its attempt state')
    expected=folder/(event['phase']+'.json')
    if (not isinstance(reference, dict) or set(reference) != {'path', 'sha256'} or (not isinstance(reference.get('sha256'), str)) or (not re.fullmatch('[0-9a-f]{64}', reference['sha256'])) or (reference.get('path') != str(expected.relative_to(root))) or (event['attempt_id'] != meta['attempt_id'])):
        raise FrozenCodeChanged('JSON request index references changed native evidence')
    if not verify_native:return event
    if not expected.is_file():raise FrozenCodeChanged('JSON request index native SHA changed')
    value=_record(expected)
    actual=value.get('metadata') if event['phase']=='request' else {k:v for k,v in value.items() if k!='record_sha256'}
    if actual!=meta:raise FrozenCodeChanged('JSON request index metadata differs from its native record')
    return event

def _read_logs(root,authority=None,*,exclude=None,metadata_only=False,for_append=False):
    events={};tails=[];paths=_segments(root)
    for path in paths:
        stat=path.stat();signature=(stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns)
        cached=_LOG_CACHE.get(str(path))
        raw=cached['raw'] if cached and cached['signature']==signature else path.read_bytes()
        parsed=[];incomplete=[];offset=0
        if cached and raw.startswith(cached['raw']) and not cached['tails']:
            parsed=list(cached['events']);offset=len(cached['raw'])
        lines=raw[offset:].splitlines(keepends=True)
        for number,line in enumerate(lines,1):
            if not line.endswith(b'\n'):
                if number!=len(lines):raise FrozenCodeChanged('JSON request index has an incomplete middle line')
                incomplete.append(dict(path=str(path),bytes=len(line),sha256=hashlib.sha256(line).hexdigest()))
                continue
            try:event=json.loads(line)
            except (ValueError,UnicodeError) as exc:raise FrozenCodeChanged('JSON request index has a corrupt complete line') from exc
            parsed.append(event)
        for event in parsed:
            if for_append:
                events[event['event_id']]=event
                continue
            event=_event(root,event,verify_native=False)
            selected=((authority is None or event['metadata']['authority']==authority) and
                (exclude is None or not exclude(event['metadata'])))
            if selected and metadata_only and not (root/event['record']['path']).is_file():
                raise FrozenCodeChanged('Projected request metadata lost its native JSON record')
            if selected and not metadata_only:_event(root,event)
            previous=events.get(event['event_id'])
            if previous is not None and previous!=event:raise FrozenCodeChanged('JSON request index event identity was reused')
            events[event['event_id']]=event
        tails.extend(incomplete)
        if len(_LOG_CACHE)>=16 and str(path) not in _LOG_CACHE:_LOG_CACHE.pop(next(iter(_LOG_CACHE)))
        _LOG_CACHE[str(path)]=dict(signature=signature,raw=raw,events=parsed,tails=incomplete)
    return paths,events,tails

def _latest(events):
    latest={};phases={}
    for event in events.values():
        key=event['attempt_id'];previous=latest.get(key)
        if previous is not None and phases[key]=='outcome':
            if event['phase']=='outcome' and previous!=event['metadata']:
                raise FrozenCodeChanged('JSON request index has conflicting terminal metadata')
            continue
        latest[key]=deepcopy(event['metadata']);phases[key]=event['phase']
    return latest

@contextmanager
def _read_lock(root):
    path=_owned(root,root/'index.lock')
    if not path.exists():
        yield
        return
    with path.open('rb') as handle:
        fcntl.flock(handle,fcntl.LOCK_SH)
        try:yield
        finally:fcntl.flock(handle,fcntl.LOCK_UN)

def append_attempt(root,metadata):
    root=_root(root);root.mkdir(parents=True,exist_ok=True,mode=0o700)
    folder=_metadata(root,metadata);phase='request' if metadata['status']=='prepared' else 'outcome'
    record=_owned(root,folder/(phase+'.json'))
    checksum=_fields(record)[0]
    body=dict(protocol=PROTOCOL,event_id=digest([PROTOCOL,metadata['attempt_id'],phase,checksum]),
        attempt_id=metadata['attempt_id'],phase=phase,record=dict(path=str(record.relative_to(root)),sha256=checksum),
        metadata=deepcopy(metadata))
    event=dict(body,identity=digest(body));_event(root,event)
    with _WRITE_LOCK:
        lock=_owned(root,root/'index.lock');fd=os.open(lock,os.O_WRONLY|os.O_CREAT,0o600)
        with os.fdopen(fd,'ab') as handle:
            fcntl.flock(handle,fcntl.LOCK_EX)
            paths,events,tails=_read_logs(root,for_append=True)
            if event['event_id'] in events:return False
            index=_owned(root,root/'index');index.mkdir(exist_ok=True,mode=0o700)
            rotate=not paths or any(tail['path']==str(paths[-1]) for tail in tails)
            path=index/(f'{len(paths)+1:08d}.jsonl') if rotate else paths[-1]
            fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_APPEND,0o600)
            with os.fdopen(fd,'ab') as stream:
                stream.write((encoded(event)+'\n').encode('utf-8'));stream.flush();os.fsync(stream.fileno())
            directory=os.open(index,os.O_RDONLY)
            try:os.fsync(directory)
            finally:os.close(directory)
    return True

def iter_attempts(root,*,authority=None,exclude=None,metadata_only=False):
    root=_root(root)
    if authority is not None and (not isinstance(authority,str) or not re.fullmatch(r'[a-z_]+',authority)):
        raise ValueError('Request authority filter must use a canonical host role')
    if exclude is not None and not callable(exclude):raise ValueError('Request metadata exclusion must be a host callable')
    with _read_lock(root):
        _,events,_=_read_logs(root,authority,exclude=exclude,metadata_only=metadata_only)
        known=_latest(events)
        if metadata_only:
            native={key:meta for key,meta in known.items() if (authority is None or meta['authority']==authority) and
                (exclude is None or not exclude(meta))}
        else:
            indexed={meta['folder']:meta for meta in known.values()}
            native=_native(root,authority,exclude=exclude,indexed=indexed)
        for event in events.values():
            meta=event['metadata']
            if ((authority is None or meta['authority']==authority) and (exclude is None or not exclude(meta)) and
                    event['attempt_id'] not in native):raise FrozenCodeChanged('Indexed request lost its native JSON')
        return sorted(native.values(),key=lambda meta:(meta.get('started_at',0),meta['attempt_id']))

def index_diagnostics(root,*,metadata_only=False):
    root=_root(root)
    with _read_lock(root):
        paths,events,tails=_read_logs(root,metadata_only=metadata_only)
        known={meta['folder']:meta for meta in _latest(events).values()}
        native_folders={str(path.parent.relative_to(root)) for path in root.glob('agents/**/request.json')}
        unindexed_outcomes=sum(meta['status']=='prepared' and (root/folder/'outcome.json').is_file() for folder,meta in known.items())
    return dict(protocol=PROTOCOL,segments=len(paths),events=len(events),incomplete_tails=tails,
        status='native_json_recovered' if tails else 'complete',facts='native_request_and_outcome_json',
        tail_policy='preserve_partial_segment_and_rotate_before_next_append',
        unindexed_native_attempts=len(native_folders-set(known)),unindexed_outcomes=unindexed_outcomes)

def rebuild_index(root,output):
    root=_root(root);output=Path(output).resolve()
    if output.exists():raise FileExistsError('Request index rebuild requires a new output path')
    if output.is_relative_to(root):raise ValueError('Request index rebuild cannot write into the source archive')
    with _read_lock(root):
        attempts=sorted(_native(root).values(),key=lambda meta:(meta.get('started_at',0),meta['attempt_id']))
        proofs={}
        for meta in attempts:
            folder=_metadata(root,meta)
            for name in ('request.json','outcome.json'):
                path=folder/name
                if path.is_file():proofs[str(path)]=sha(path)
        body=dict(protocol=SNAPSHOT_PROTOCOL,source_root=str(root),attempts=attempts,protected=proofs)
        value=dict(body,identity=digest(body));immutable_json(output,value);output.chmod(0o600)
    return value
