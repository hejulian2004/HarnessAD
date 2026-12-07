from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import Path
import time

from harnessad.core.common import FrozenCodeChanged, digest, immutable_json, read_json, sha

AUTHORIZATION = 'streaming_unknown_retry_authorization_v1'
ORIGIN = 'streaming_unknown_retry_origin_v1'
CLAIM = 'streaming_unknown_retry_claim_v1'
RESULT = 'streaming_unknown_retry_claim_result_v1'
SERIES = 'streaming_unknown_retry_series_v1'
_SINGLE_POST = ContextVar('authorized_unknown_single_post',default=False)

def _fail(message):
    raise FrozenCodeChanged('Authorized streaming retry: '+message)

def _read(path):
    path=Path(path)
    if path.is_symlink() or path.resolve()!=path:
        _fail('receipt path is not canonical')
    value=read_json(path)
    if value.get('identity')!=digest({key:item for key,item in value.items() if key!='identity'}):
        _fail('receipt identity changed')
    return value

def _save(path,body):
    path=Path(path)
    value=dict(body,identity=digest(body))
    try:immutable_json(path,value)
    except (OSError,ValueError,TypeError) as exc:
        raise FrozenCodeChanged('Authorized streaming retry: immutable receipt conflict') from exc
    for folder in (path.parent,path.parent.parent):
        descriptor=os.open(folder,os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(descriptor)
        finally:os.close(descriptor)
    return value

def _ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=sha(path))

def _checked(reference):
    path=Path(reference['path'])
    if set(reference)!={'path','sha256'} or path.is_symlink() or path.resolve()!=path or sha(path)!=reference['sha256']:
        _fail('source or counter reference changed')
    return path

def authorization(run_identity,reason,*,scope=None,max_additional_attempts=3,backoff_seconds=(10,30,60)):
    body=dict(protocol=AUTHORIZATION,run_identity=run_identity,reason=reason,scope={'authority':'discovery'} if scope is None else scope,
        max_additional_attempts=max_additional_attempts,backoff_seconds=list(backoff_seconds))
    _validate_authorization(dict(body,identity=digest(body)),run_identity)
    return dict(body,identity=digest(body))

def _validate_authorization(value,run_identity):
    if (not isinstance(run_identity,str) or not run_identity or set(value)!={'protocol','run_identity','reason','scope','max_additional_attempts','backoff_seconds','identity'} or
            value['protocol']!=AUTHORIZATION or value['run_identity']!=run_identity or
            value['identity']!=digest({key:item for key,item in value.items() if key!='identity'}) or
            not isinstance(value['reason'],str) or not value['reason'].strip() or
            type(value['max_additional_attempts']) is not int or not 1<=value['max_additional_attempts']<=10 or
            not isinstance(value['scope'],dict) or not value['scope'] or
            set(value['scope'])-{'authority','agent','dataset','category','component','task_id'} or
            any(not isinstance(item,str) or not item for item in value['scope'].values()) or
            len(value['backoff_seconds'])!=value['max_additional_attempts'] or
            any(type(item) not in (int,float) or not 0<=item<=60 for item in value['backoff_seconds'])):
        _fail('requires an explicit bounded run authorization')

def _semantic_scope(binding):
    return {key:item for key,item in binding['api_scope'].items() if key not in ('root','stage_path','instance')}

def _origin_id(binding):
    return digest(dict(run_identity=binding['run_identity'],request_id=binding['request_id'],
        wire_sha256=binding['wire_sha256'],scope=_semantic_scope(binding)))

def _claim_rows(folder):
    paths=sorted((folder/'claims').glob('*.json'))
    if {path.name for path in (folder/'results').glob('*.json')}-{path.name for path in paths}:
        _fail('retry result lost its reserved claim')
    ordinals=[int(path.stem) for path in paths]
    if ordinals and ordinals!=list(range(ordinals[0],ordinals[-1]+1)):
        _fail('retry claim sequence has a gap')
    return [_ref(folder/'results'/path.name) if (folder/'results'/path.name).is_file() else _ref(path) for path in paths]

def series_snapshot(binding):
    archive=binding.get('archive_root')
    if not archive:return None
    root=Path(archive).parent/'unknown_retries'
    alias=root/'requests'/(digest(binding)+'.json')
    if not alias.exists():
        source_request=Path(archive).parent/'request.json'
        if source_request.is_file():
            declaration=read_json(source_request).get('unknown_retry_policy')
            if declaration is not None:
                scope=declaration.get('scope') if isinstance(declaration,dict) else None
                if not isinstance(scope,dict) or not scope:
                    _fail('source run lost its frozen retry policy declaration')
                if all(binding['api_scope'].get(key)==item for key,item in scope.items()):
                    _fail('source run policy lost its authorization or request counter series')
        if (root/'authorization.json').exists():
            auth=_read(root/'authorization.json')
            if all(binding['api_scope'].get(key)==item for key,item in auth['scope'].items()):
                _fail('authorized source request lost its existing counter series')
        return None
    link=_read(alias);series=Path(link['series'])
    if not series.is_relative_to(root/'series') or series.resolve()!=series:
        _fail('source retry series escaped its run')
    value=_read(series/'input.json')
    if link['binding_identity']!=digest(binding) or value['binding']!=binding:
        _fail('source retry series belongs to a different logical request')
    if value.get('protocol')!=SERIES or value['authorization']!=_ref(root/'authorization.json'):
        _fail('source retry series lost its exact run authorization')
    _validate_authorization(_read(_checked(value['authorization'])),binding['run_identity'])
    origin=value['origin'];current=_claim_rows(series)
    if origin['origin_id']!=_origin_id(origin['original_binding']):_fail('source retry origin changed')
    claims=[*origin['prior_claims'],*current]
    protected={str(path):sha(path) for path in (alias,series/'input.json',root/'authorization.json')}
    for ordinal,reference in enumerate(claims,1):
        row=_read(_checked(reference));protected[reference['path']]=reference['sha256']
        if (row.get('protocol') not in (CLAIM,RESULT) or row.get('ordinal')!=ordinal or
                row.get('origin_id')!=origin['origin_id'] or row.get('wire_sha256')!=binding['wire_sha256'] or
                row.get('scope')!=_semantic_scope(binding)):
            _fail('source retry counter prefix changed')
        if row['protocol']==RESULT:
            claim=_read(_checked(row['claim']));protected[row['claim']['path']]=row['claim']['sha256']
            if any(claim.get(key)!=row.get(key) for key in ('ordinal','origin_id','wire_sha256','scope')):
                _fail('source retry outcome differs from its reserved claim')
        for name,checksum in row.get('protected',{}).items():
            _checked(dict(path=name,sha256=checksum));protected[name]=checksum
    baseline=series/'baseline.json'
    if baseline.exists():
        base=_read(baseline);protected[str(baseline)]=sha(baseline)
        if base['binding_identity']!=digest(binding):_fail('source retry baseline changed')
        permitted={str(_checked(reference)) for reference in base['prepared']}
        protected.update({reference['path']:reference['sha256'] for reference in base['prepared']})
        for path in (series/'claims').glob('*.json'):
            row=_read(path);permitted.add(row['prepared_path']);protected[str(path)]=sha(path)
        folder=Path(archive).parent/'durable_requests/requests'/digest(dict(
            run_identity=binding['run_identity'],request_id=binding['request_id'],api_scope=binding['api_scope']))
        if any(str(path) not in permitted for path in (folder/'prepared').glob('*.json')):
            _fail('source durable attempt lost its bounded retry claim')
    elif current:
        _fail('source retry claims lost their immutable original prefix')
    unprepared=[]
    while claims:
        last=_read(_checked(claims[-1]))
        if last.get('protocol')!=CLAIM or Path(last['prepared_path']).exists():break
        source_run=Path(archive).parent
        with (source_run/'controller.lock').open('rb') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
            except BlockingIOError:_fail('unused reservation still belongs to a live controller')
            if Path(last['prepared_path']).exists():_fail('unused reservation was dispatched during handoff')
        unprepared.insert(0,claims.pop())
    body=dict(protocol=SERIES,origin_id=origin['origin_id'],original_binding=origin['original_binding'],
        claims=claims,protected=protected)
    if unprepared:body['unprepared_claims']=unprepared
    return dict(body,identity=digest(body))

def retry_origin(source_binding,source_unknown_ref,*,prior_claims=None):
    source_binding=deepcopy(source_binding)
    unknown=_read(_checked(source_unknown_ref))
    source_folder=Path(source_unknown_ref['path']).parent.parent
    source_input=_read(source_folder/'input.json')
    if source_input.get('binding')!=source_binding or unknown.get('input_identity')!=digest(source_binding):
        _fail('unknown source does not bind the exact original wire input')
    snapshot=series_snapshot(source_binding)
    original=snapshot['original_binding'] if snapshot else source_binding
    inherited=snapshot['claims'] if snapshot else []
    if prior_claims is not None and prior_claims!=inherited:
        _fail('explicit inherited claims differ from the source series')
    body=dict(protocol=ORIGIN,origin_id=_origin_id(original),original_binding=original,
        source_binding=source_binding,source_unknown_ref=deepcopy(source_unknown_ref),prior_claims=inherited)
    if snapshot and snapshot.get('unprepared_claims'):body['unprepared_claims']=snapshot['unprepared_claims']
    return dict(body,identity=digest(body))

@contextmanager
def single_post():
    token=_SINGLE_POST.set(True)
    try:yield
    finally:_SINGLE_POST.reset(token)

def single_post_active():
    return _SINGLE_POST.get()

@dataclass(frozen=True)
class RetryClaim:
    path: Path
    value: dict

class UnknownRetryPolicy:
    def __init__(self,root,run_identity,auth,*,sleep=time.sleep):
        self.root=Path(root).resolve();self.run_identity=run_identity;self.authorization=deepcopy(auth);self.sleep=sleep
        _validate_authorization(auth,run_identity)
        _save(self.root/'authorization.json',{key:item for key,item in auth.items() if key!='identity'})

    def matches(self,binding):
        return all(binding['api_scope'].get(key)==item or key=='agent' and item=='*'
            for key,item in self.authorization['scope'].items())

    def _origin(self,binding,origin):
        imported=origin is not None
        if origin is None:
            body=dict(protocol=ORIGIN,origin_id=_origin_id(binding),original_binding=deepcopy(binding),
                source_binding=deepcopy(binding),source_unknown_ref=None,prior_claims=[])
            origin=dict(body,identity=digest(body))
        if (origin.get('protocol')!=ORIGIN or origin.get('identity')!=digest({key:item for key,item in origin.items() if key!='identity'}) or
                origin['origin_id']!=_origin_id(origin['original_binding']) or
                origin['original_binding']['wire_sha256']!=binding['wire_sha256'] or
                _semantic_scope(origin['original_binding'])!=_semantic_scope(binding)):
            _fail('retry origin changed the wire body or logical scope')
        if imported:
            rebuilt=retry_origin(origin['source_binding'],origin['source_unknown_ref'])
            if rebuilt!=origin:
                _fail('retry origin lost a previously spent slot')
        rows=origin['prior_claims']
        if len(rows)>self.authorization['max_additional_attempts']:
            _fail('inherited retry series already exceeds its cap')
        for ordinal,reference in enumerate(rows,1):
            row=_read(_checked(reference))
            if (row.get('protocol') not in (CLAIM,RESULT) or row.get('ordinal')!=ordinal or
                    row.get('origin_id')!=origin['origin_id'] or row.get('wire_sha256')!=binding['wire_sha256'] or
                    row.get('scope')!=_semantic_scope(binding)):
                _fail('inherited retry claim identity or ordering changed')
            if row['protocol']==RESULT and row.get('status') not in ('unknown','not_sent'):
                _fail('retry source already has a closed terminal outcome')
            if row['protocol']==RESULT:
                claim=_read(_checked(row['claim']))
                if any(claim.get(key)!=row.get(key) for key in ('ordinal','origin_id','wire_sha256','scope')):
                    _fail('inherited result differs from its dispatch claim')
            for name,checksum in row.get('protected',{}).items():_checked(dict(path=name,sha256=checksum))
        return deepcopy(origin),imported

    def _claim(self,folder,binding,origin,ordinal,durable_folder):
        attempts=sorted((durable_folder/'prepared').glob('*.json'))
        previous=_ref(attempts[-1]) if attempts else None
        body=dict(protocol=CLAIM,ordinal=ordinal,origin_id=origin['origin_id'],wire_sha256=binding['wire_sha256'],
            scope=_semantic_scope(binding),authorization=_ref(self.root/'authorization.json'),binding_identity=digest(binding),
            previous_prepared=previous,prepared_path=str(durable_folder/'prepared'/f'{len(attempts)+1:06d}.json'))
        path=folder/'claims'/f'{ordinal:02d}.json'
        value=_read(path) if path.exists() else _save(path,body)
        if any(value.get(key)!=item for key,item in body.items() if key not in ('previous_prepared','prepared_path')):
            _fail('reserved retry claim belongs to a different request')
        return RetryClaim(path,value)

    def allow_retry(self,claim,binding,previous):
        if not isinstance(claim,RetryClaim) or _read(claim.path)!=claim.value or claim.value['binding_identity']!=digest(binding):
            _fail('unknown retry has no persisted claim')
        return claim.value['previous_prepared']==_ref(previous)

    def before_prepare(self,claim,binding,path):
        if (not isinstance(claim,RetryClaim) or _read(claim.path)!=claim.value or
                claim.value['binding_identity']!=digest(binding) or claim.value['prepared_path']!=str(path)):
            _fail('retry dispatch escaped its preclaimed durable slot')

    def _baseline(self,folder,binding,durable_folder,*,create):
        path=folder/'baseline.json'
        if not path.exists():
            if not create:_fail('retry series lost its original durable prefix')
            _save(path,dict(binding_identity=digest(binding),prepared=[_ref(p) for p in sorted((durable_folder/'prepared').glob('*.json'))]))
        value=_read(path)
        if value['binding_identity']!=digest(binding):_fail('retry baseline belongs to another request')
        permitted={str(_checked(reference)) for reference in value['prepared']}
        for path in (folder/'claims').glob('*.json'):
            claim=_read(path)
            if claim['binding_identity']!=digest(binding):_fail('retry claim belongs to another binding')
            permitted.add(claim['prepared_path'])
        actual={str(path) for path in (durable_folder/'prepared').glob('*.json')}
        if not actual<=permitted:_fail('durable attempt has no matching original prefix or retry claim')

    def _physical(self,durable,binding,folder,prepared):
        protected={}
        for path in (prepared,folder/'unknown'/prepared.name,folder/'not_sent'/prepared.name,
                folder/'known_failure'/prepared.name,folder/'native'/prepared.name):
            if path.is_file():protected[str(path)]=sha(path)
        native=durable._native_frontier(folder/'native'/prepared.name,binding)
        closed=False
        if native is not None:
            meta,outcome,owner=native
            for name in ('request.json','dispatch.json','outcome.json','response.json','stream.raw'):
                path=owner/name
                if path.is_file():protected[str(path)]=sha(path)
            closed=outcome is not None and outcome.get('status') in ('http_success','http_error','remote_stream_error')
            raw=owner/'stream.raw'
            if not closed and raw.is_file():
                for line in raw.read_bytes().splitlines():
                    if not line.startswith(b'data:'):continue
                    try:event=json.loads(line[5:].strip())
                    except (ValueError,UnicodeError):continue
                    if isinstance(event,dict) and event.get('type') in ('response.completed','response.incomplete','response.failed'):
                        closed=True;break
        return protected,closed

    def _retry_delay(self,durable,binding,folder,prepared,ordinal):
        if prepared is None:return self.authorization['backoff_seconds'][ordinal-1]
        native=durable._native_frontier(folder/'native'/prepared.name,binding)
        if native is not None:
            _,outcome,_=native
            if outcome is not None and outcome.get('status')=='transport_error':
                if outcome.get('error_type') in ('TimeoutError','StreamIncompleteError'):
                    return 0
                exception=(outcome.get('error_details') or {}).get('exception',{})
                message=str(exception.get('message','')).lower()
                if any(text in message for text in ('peer closed connection',
                        'incomplete chunked read','server disconnected','connection reset by peer')):
                    return 0
        return self.authorization['backoff_seconds'][ordinal-1]

    def complete(self,durable,client,messages,tools,request_id,once,*,tool_choice=None,origin=None):
        from harnessad.transport.durable import UnknownRequestOutcome
        binding=durable._binding(client,messages,tools,request_id,tool_choice)
        if not self.matches(binding):
            if origin is not None:_fail('imported replacement is outside the explicit authorization scope')
            return once()
        if not getattr(client,'streaming_transport',False):_fail('authorization supports only native streaming transport')
        origin,imported=self._origin(binding,origin)
        folder=self.root/'series'/origin['origin_id']
        durable_folder=durable.root/'requests'/digest(dict(run_identity=durable.run_identity,request_id=str(request_id),api_scope=binding['api_scope']))
        if not (folder/'input.json').exists() and list((durable_folder/'prepared').glob('*.json')):
            _fail('existing durable attempts lost their original retry counter series')
        folder.mkdir(parents=True,exist_ok=True)
        with (folder/'lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            _save(folder/'input.json',dict(protocol=SERIES,binding=binding,origin=origin,authorization=_ref(self.root/'authorization.json')))
            _save(self.root/'requests'/(digest(binding)+'.json'),dict(binding_identity=digest(binding),series=str(folder)))
            existing=_claim_rows(folder)
            for ordinal,reference in enumerate(existing,len(origin['prior_claims'])+1):
                row=_read(_checked(reference))
                if (row.get('protocol') not in (CLAIM,RESULT) or row.get('ordinal')!=ordinal or
                        row.get('origin_id')!=origin['origin_id'] or row.get('wire_sha256')!=binding['wire_sha256'] or
                        row.get('scope')!=_semantic_scope(binding)):
                    _fail('current retry counter changed its logical binding')
                for name,checksum in row.get('protected',{}).items():_checked(dict(path=name,sha256=checksum))
            baseline_exists=(folder/'baseline.json').exists()
            if baseline_exists:self._baseline(folder,binding,durable_folder,create=False)
            if (durable_folder/'response.json').exists():return once()
            if not imported and not existing and not baseline_exists:
                try:return once(track_native=True)
                except UnknownRequestOutcome:
                    attempts=sorted((durable_folder/'prepared').glob('*.json'))
                    if not attempts:raise
                    _,closed=self._physical(durable,binding,durable_folder,attempts[-1])
                    if closed:_fail('native response is already terminal; local validation cannot authorize another send')
            self._baseline(folder,binding,durable_folder,create=not baseline_exists)
            offset=len(origin['prior_claims'])
            for ordinal in range(offset+1,self.authorization['max_additional_attempts']+1):
                result_path=folder/'results'/f'{ordinal:02d}.json'
                if result_path.exists():
                    result=_read(result_path)
                    if (result['protocol']!=RESULT or result['ordinal']!=ordinal or
                            result['origin_id']!=origin['origin_id'] or result['wire_sha256']!=binding['wire_sha256'] or
                            result['scope']!=_semantic_scope(binding) or result['claim']!=_ref(folder/'claims'/f'{ordinal:02d}.json')):
                        _fail('retry result changed its exact dispatch claim')
                    if result['status'] not in ('unknown','not_sent'):_fail('closed retry outcome cannot be resent')
                    for name,checksum in result['protected'].items():_checked(dict(path=name,sha256=checksum))
                    continue
                if durable.control is not None:durable.control.check()
                claim=self._claim(folder,binding,origin,ordinal,durable_folder)
                prepared=Path(claim.value['prepared_path'])
                if not prepared.exists():
                    reference=claim.value['previous_prepared']
                    previous=Path(reference['path']) if reference is not None else None
                    delay=self._retry_delay(durable,binding,durable_folder,previous,ordinal)
                    self.sleep(delay)
                    if durable.control is not None:durable.control.check()
                try:
                    with single_post():response=once(retry_claim=claim,track_native=True)
                except UnknownRequestOutcome:
                    protected,closed=self._physical(durable,binding,durable_folder,prepared)
                    _save(result_path,dict(protocol=RESULT,ordinal=ordinal,origin_id=origin['origin_id'],
                        wire_sha256=binding['wire_sha256'],scope=_semantic_scope(binding),claim=_ref(claim.path),
                        status='closed_native_unusable' if closed else 'unknown',protected=protected))
                    if closed:_fail('native response is already terminal; retry stopped without executing partial output')
                    continue
                except BaseException as exc:
                    if prepared.exists():
                        protected,closed=self._physical(durable,binding,durable_folder,prepared)
                        not_sent=(durable_folder/'not_sent'/prepared.name).is_file()
                        status='not_sent' if not_sent else 'known_http_failure' if closed else 'stopped_local_error'
                        _save(result_path,dict(protocol=RESULT,ordinal=ordinal,origin_id=origin['origin_id'],
                            wire_sha256=binding['wire_sha256'],scope=_semantic_scope(binding),claim=_ref(claim.path),
                            status=status,protected=protected,error_type=type(exc).__name__))
                    raise
                else:
                    protected,_=self._physical(durable,binding,durable_folder,prepared)
                    reference=_ref(durable_folder/'response.json');protected[reference['path']]=reference['sha256']
                    _save(result_path,dict(protocol=RESULT,ordinal=ordinal,origin_id=origin['origin_id'],
                        wire_sha256=binding['wire_sha256'],scope=_semantic_scope(binding),claim=_ref(claim.path),
                        status='completed',protected=protected,response=reference))
                    return response
            raise UnknownRequestOutcome('Authorized streaming unknown retries exhausted (maximum '+
                str(self.authorization['max_additional_attempts'])+' extra attempts); '+str(folder))
