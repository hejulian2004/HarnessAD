from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import gzip
import hashlib
import http.client
import inspect
import io
import json
import os
from pathlib import Path
import re
import time
import urllib.error
from urllib.parse import urlsplit, urlunsplit, parse_qsl, urlencode
import uuid

from harnessad.core.common import ROOT, FrozenCodeChanged, encoded, immutable_json, resolve
from harnessad.core.task_response_buffer import buffering, defer_response_commit, payload_exists, read_bytes, stage_bytes
from harnessad.core.managed_runtime import managed

_SCOPE=ContextVar('harness_api_scope',default={})
_SECRET_KEYS={'authorization','proxy-authorization','api-key','api_key','apikey','password',
              'access_token','refresh_token','client_secret','cookie','set-cookie'}

class ApiArchiveError(FrozenCodeChanged):
    pass

def _hash(raw):return hashlib.sha256(raw).hexdigest()

def _slug(value):
    original=str(value or 'default')
    text=re.sub('[^a-zA-Z0-9_.-]+','_',original)[:70]
    if text in ('','.','..'):text='item'
    return text if text==original else text+'_'+_hash(original.encode())[:10]

def _private_path(value):
    parts=set(Path(str(value or '')).parts)
    return bool(parts&{'acceptance','selection','selection_baseline','private_validation','panel','fixed_panel'}
                or any(re.fullmatch(r'pair_\d+',part) for part in parts))

@contextmanager
def api_scope(agent=None,**metadata):
    merged=dict(_SCOPE.get());merged.update({k:v for k,v in metadata.items() if v is not None})
    if agent is not None:merged['agent']=agent
    if _SCOPE.get().get('authority') in ('private_validation','final_test'):
        merged['authority']=_SCOPE.get()['authority']
    token=_SCOPE.set(merged)
    try:yield
    finally:_SCOPE.reset(token)

def archive_root(default):
    return _SCOPE.get().get('root') or str(default)

def agent_scope(agent,inherit_agent=False):
    def decorate(function):
        signature=inspect.signature(function)
        @wraps(function)
        def wrapped(*args,**kwargs):
            bound=signature.bind_partial(*args,**kwargs).arguments
            resolved_agent=agent(bound) if callable(agent) else agent
            config=bound.get('config') or {};client=bound.get('client')
            meta={};current=_SCOPE.get()
            if not current.get('root'):
                ledger=config.get('budget',{}).get('ledger') if isinstance(config,dict) else None
                archive=getattr(client,'archive',None)
                command=bound.get('args')
                if command is not None and getattr(command,'output',None):
                    meta['root']=str(resolve(command.output)/'api_requests')
                elif ledger:meta['root']=str(resolve(ledger).parent/'api_requests')
                elif archive is not None:meta['root']=str(archive.root)
            sample=bound.get('sample') or bound.get('row') or bound.get('record') or {}
            if isinstance(sample,dict):
                for key,target in (('id','task_id'),('source','dataset'),('category','category')):
                    if sample.get(key) is not None:meta[target]=sample[key]
            scope=bound.get('scope') or {}
            records=bound.get('records')
            if isinstance(scope,dict):
                meta['scope_id']=scope.get('identity')
                if records is None:records=scope.get('rows')
                if any(s in scope.get('scope','').lower() for s in ('private','panel','acceptance','test')):
                    meta['authority']='private_validation'
            if records is None and isinstance(bound.get('report'),dict):records=bound['report'].get('records')
            if records:
                datasets={r.get('source') for r in records};categories={r.get('canonical_category',r.get('category')) for r in records}
                if len(datasets)==1:meta['dataset']=next(iter(datasets))
                if len(categories)==1:meta['category']=next(iter(categories))
            for candidate in (bound.get('index'),bound.get('diagnosis')):
                if isinstance(candidate,dict) and candidate.get('aggregation_key'):
                    dataset,category=candidate['aggregation_key'].split('/',1)
                    meta.update(dataset=dataset,category=category)
            folder=bound.get('folder') or bound.get('output')
            if folder:
                meta['stage_path']=str(folder);meta['instance']=Path(folder).name
                if _private_path(folder):meta['authority']='private_validation'
            project=bound.get('project') or {}
            assignment=bound.get('assignment') or (project.get('component_assignment') if isinstance(project,dict) else None)
            if isinstance(assignment,dict):
                meta['instance']=assignment.get('agent_id',assignment.get('role'))
                meta['component']=assignment.get('role')
            role=bound.get('role')
            if role=='private_validation':meta['authority']='private_validation'
            elif role=='discovery_learning':meta.setdefault('authority','discovery')
            if not current.get('authority') and not meta.get('authority'):
                meta['authority']='discovery' if resolved_agent.split('/')[0] in {'detection','tracking','evolution'} else 'infrastructure'
            payload=bound.get('payload')
            if isinstance(payload,dict):
                for key,target in (('task_id','task_id'),('source','dataset'),('category','category')):
                    if payload.get(key) is not None:meta.setdefault(target,payload[key])
            with api_scope(None if inherit_agent and current.get('agent') else resolved_agent,**meta):
                return function(*args,**kwargs)
        return wrapped
    return decorate

def inferred_agent(request_id,service):
    name=str(request_id)
    for prefix,role in (('category-propose:','evolution/component'),
        ('tracking:','tracking/investigation'),('trajectory:','tracking/legacy_review'),('evolution-manager','evolution/manager'),
        ('project-review','evolution/project'),('generalization-critic','evolution/critic'),
        ('mechanism-critic','evolution/critic'),('compose','evolution/compose'),
        ('concurrency','system/concurrency_probe')):
        if name.startswith(prefix):return role
    return 'detection/inspection' if service=='llm' else 'system/'+service

def _safe(value,secrets=()):
    if isinstance(value,dict):
        return {k:('[REDACTED]' if k.lower() in _SECRET_KEYS and not isinstance(v,(dict,list)) else _safe(v,secrets)) for k,v in value.items()}
    if isinstance(value,list):return [_safe(v,secrets) for v in value]
    if isinstance(value,str):
        for secret in secrets:
            if secret and (len(secret)>=8 or value==secret or 'Bearer '+secret in value):
                value=value.replace(secret,'[REDACTED]')
        return value
    return value

class RequestArchive:
    def __init__(self,config=None,root=None):
        config=config or {};ledger=config.get('budget',{}).get('ledger')
        self.root=Path(root or (resolve(ledger).parent/'api_requests' if ledger else
            _SCOPE.get().get('root') or Path.cwd().resolve()/'artifacts/harnessad/api_requests')).resolve()
        self.config_identity = _hash(encoded(config).encode()) if config and not managed() else None
        self.execution_identity={k:config[k] for k in ('expected_code_identity','rsi_components_identity','policy_dir') if k in config}

    def _directory(self,path):
        path=Path(path)
        if not path.resolve().is_relative_to(self.root):raise ApiArchiveError('Archive path escaped its root')
        path.mkdir(parents=True,exist_ok=True,mode=0o700)
        for parent in (path,*path.parents):
            if not parent.is_relative_to(self.root):break
            os.chmod(parent,0o700)

    def _blob(self,raw,authority,*,buffered=False):
        checksum=_hash(raw);folder=self.root/'blobs'/_slug(authority)/checksum[:2]
        self._directory(folder);path=folder/(checksum+'.gz')
        if payload_exists(path):
            pass
        elif buffered and stage_bytes(path,gzip.compress(raw,mtime=0)):
            pass
        else:
            temporary=folder/('.staging-'+uuid.uuid4().hex)
            fd=os.open(temporary,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
            try:
                with os.fdopen(fd,'wb') as stream:
                    stream.write(gzip.compress(raw,mtime=0));stream.flush();os.fsync(stream.fileno())
                os.replace(temporary,path)
            finally:
                if temporary.exists():temporary.unlink()
        return dict(path=str(path.relative_to(self.root)),sha256=checksum,bytes=len(raw),compression='gzip')

    def _externalize(self,value,authority,*,buffered=False):
        if isinstance(value,dict):
            return {k:self._externalize(v,authority,buffered=buffered) for k,v in value.items()}
        if isinstance(value,list):
            return [self._externalize(v,authority,buffered=buffered) for v in value]
        if isinstance(value,str) and value.startswith('data:'):
            return {'$api_archive_blob':self._blob(value.encode(),authority,buffered=buffered),'encoding':'utf8'}
        return value

    def _write(self,path,value,*,buffered=False):
        try:
            record = value if managed() else dict(value, record_sha256=_hash(encoded(value).encode()))
            if buffered and stage_bytes(path,(encoded(record)+'\n').encode()):
                return
            self._directory(Path(path).parent)
            immutable_json(path,record)
            os.chmod(path,0o600)
        except ApiArchiveError:raise
        except Exception as exc:raise ApiArchiveError('Cannot persist API archive record: '+type(exc).__name__) from exc

    def _index(self,metadata):
        if managed():
            return
        from harnessad.transport.request_index import append_attempt
        self._directory(self.root)
        append_attempt(self.root,metadata)

    def _index_outcome(self,value):
        if not defer_response_commit((self.root,value['attempt_id']),lambda:self._index(value)):
            self._index(value)

    def prepare_async(self,*args,**kwargs):
        from harnessad.transport.archive_queue import submit
        return submit('prepare',self._prepare,*args,**kwargs)

    def prepare(self,*args,**kwargs):
        return self.prepare_async(*args,**kwargs).result()

    def _prepare(self,request,request_id,attempt=0,billing_id=None,service='llm',secrets=()):
        try:
            self._directory(self.root)
            meta=dict(_SCOPE.get());meta.pop('root',None)
            meta.setdefault('agent',inferred_agent(request_id,service));meta.setdefault('authority','infrastructure')
            family,_,function=meta['agent'].partition('/')
            identity=uuid.uuid4().hex
            folder=(self.root/'agents'/_slug(family)/_slug(function or 'default')/_slug(meta['authority'])/
                _slug(meta.get('instance'))/('request_'+_hash(str(request_id).encode())[:20])/f'attempt_{attempt:03d}_{identity}')
            self._directory(folder)
            raw=request.data;body=None;raw_blob=None;redacted=False;wire_format='none'
            if raw is not None:
                try:
                    original=json.loads(raw);cleaned=_safe(original,secrets);redacted=cleaned!=original
                    body=self._externalize(cleaned,meta['authority'],buffered=True)
                    if encoded(original).encode()==raw:wire_format='harness_encoded_v1'
                    else:
                        wire_format='redacted_json' if redacted else 'raw_blob'
                        sanitized=encoded(cleaned).encode() if redacted else raw
                        raw_blob=self._blob(sanitized,meta['authority'],buffered=True)
                except (ValueError,UnicodeError):
                    wire_format='raw_blob';sanitized=_safe(raw.decode('utf-8',errors='replace'),secrets).encode()
                    raw_blob=self._blob(sanitized,meta['authority'],buffered=True);redacted=sanitized!=raw
            url=urlsplit(request.full_url)
            target=urlunsplit((url.scheme,url.netloc.rsplit('@',1)[-1],url.path,urlencode([
                (k,'[REDACTED]' if k.lower() in _SECRET_KEYS|{'key','token','secret'} else v)
                for k,v in parse_qsl(url.query,keep_blank_values=True)]),''))
            meta.update(version=1,attempt_id=identity,request_id=str(request_id),billing_id=billing_id,
                attempt=attempt,service=service,status='prepared',started_at=time.time(),
                folder=str(folder.relative_to(self.root)),config_identity=self.config_identity,
                execution_identity=self.execution_identity,
                training_eligible=False,network_dispatch_started=False)
            meta=_safe(meta,secrets)
            record=dict(metadata=meta,method=request.get_method(),target=_safe(target,secrets),
                endpoint_identity=_hash(request.full_url.encode()),headers=_safe({k:v for k,v in request.header_items()
                    if k.lower() in {'content-type','x-request-id','accept'}},secrets),body=body,raw_blob=raw_blob,
                wire_format=wire_format,wire_sha256=_hash(raw) if raw is not None else None,
                credentials_redacted=redacted)
            if buffering():
                body_fields = {name:record.pop(name) for name in ('body','raw_blob','wire_format')}
                self._write(folder/'request_body.json',body_fields,buffered=True)
                if managed():
                    record['body_deferred'] = True
                else:
                    record['body_identity'] = _hash(encoded(body_fields).encode())
            self._write(folder/'request.json',record);self._index(meta)
            from harnessad.transport.request_frontier import link_archive_attempt
            link_archive_attempt(self,folder,meta)
            return ArchivedAttempt(self,folder,meta,tuple(secrets))
        except ApiArchiveError:raise
        except Exception as exc:raise ApiArchiveError('Cannot persist API request: '+type(exc).__name__) from exc

class ArchivedAttempt:
    def __init__(self,archive,folder,metadata,secrets):
        self.archive,self.folder,self.metadata,self.secrets=archive,folder,metadata,secrets
        self.finished=False;self.dispatched=False
        self.response_task=None

    def finish(self,status,**fields):
        from harnessad.transport.archive_queue import submit
        if self.response_task is not None:self.response_task.result()
        return submit('archive',self._finish,status,**fields).result()

    def _finish(self,status,**fields):
        try:
            finished_at = time.time()
            if buffering():
                self.archive._write(self.folder/'outcome_details.json',
                    _safe(fields,self.secrets),buffered=True)
                fields = {name:fields[name] for name in (
                    'http_status','model','usage','error_type','server_received',
                    'application_request_sent','send_evidence') if name in fields}
            value=_safe(dict(self.metadata,status=status,finished_at=finished_at,**fields),self.secrets)
            self.archive._write(self.folder/'outcome.json',value,buffered=True);self.archive._index_outcome(value)
            self.finished=True
        except ApiArchiveError:raise
        except Exception as exc:raise ApiArchiveError('Cannot persist API outcome: '+type(exc).__name__) from exc

    def not_sent(self,error):
        if not self.finished:
            self.finish('not_sent' if not self.dispatched else 'interrupted_unknown',error_type=type(error).__name__)

    def open_json(self,opener,request,timeout):
        try:
            self.archive._write(self.folder/'dispatch.json',dict(attempt_id=self.metadata['attempt_id'],at=time.time()))
            self.dispatched=True
            self.metadata['network_dispatch_started']=True
            with opener.open(request,timeout=timeout) as response:
                raw=response.read();status=getattr(response,'status',200)
                headers={k:v for k,v in getattr(response,'headers',{}).items()
                    if k.lower() in {'content-type','x-request-id','retry-after','date'}}
            try:value=json.loads(raw)
            except (ValueError,UnicodeError) as exc:
                self._response(raw,status,headers,None)
                self.finish('invalid_json',http_status=status,error_type=type(exc).__name__)
                raise
            self._response(raw,status,headers,value)
            self.finish('http_success',http_status=status,model=value.get('model') if isinstance(value,dict) else None,
                        usage=value.get('usage') if isinstance(value,dict) else None)
            return value
        except urllib.error.HTTPError as exc:
            raw=exc.read();exc.fp=io.BytesIO(raw)
            headers={k:v for k,v in (exc.headers or {}).items()
                     if k.lower() in {'content-type','x-request-id','retry-after','date'}}
            self._response(raw,exc.code,headers,None)
            self.finish('http_error',http_status=exc.code,error_type=type(exc).__name__)
            raise
        except (urllib.error.URLError,TimeoutError,ConnectionError,http.client.HTTPException) as exc:
            self.finish('transport_error',error_type=type(exc).__name__,server_received='unknown')
            raise
        except BaseException as exc:
            if not self.finished and not isinstance(exc,ApiArchiveError):self.not_sent(exc)
            raise

    def _response(self,raw,status,headers,value):
        from harnessad.transport.archive_queue import submit
        self.response_task=submit('archive',self._persist_response,raw,status,headers,value)

    def _persist_response(self,raw,status,headers,value):
        try:
            if value is None:
                try:value=json.loads(raw)
                except (ValueError,UnicodeError):pass
            cleaned=_safe(value,self.secrets) if value is not None else None
            sanitized=raw
            if value is not None and cleaned!=value:sanitized=encoded(cleaned).encode()
            else:
                for secret in self.secrets:
                    if secret and len(secret)>=8:sanitized=sanitized.replace(secret.encode(),b'[REDACTED]')
            body=self.archive._externalize(cleaned,self.metadata['authority'],buffered=True) if value is not None else None
            self.archive._write(self.folder/'response.json',dict(http_status=status,headers=_safe(headers,self.secrets),
                body=body,raw_blob=self.archive._blob(sanitized,self.metadata['authority'],buffered=True),
                wire_sha256=_hash(raw)),buffered=True)
        except ApiArchiveError:raise
        except Exception as exc:raise ApiArchiveError('Cannot persist API response: '+type(exc).__name__) from exc

def open_json(opener,request,timeout=120,*,service='http',request_id=None,secrets=()):
    archive=RequestArchive()
    attempt=archive.prepare(request,request_id or service+':'+uuid.uuid4().hex,service=service,secrets=secrets)
    return attempt.open_json(opener,request,timeout)

def read_blob(record,root):
    root=Path(root).resolve()
    path=(root/record['path']).resolve()
    if not path.is_relative_to(root):raise ApiArchiveError('Blob reference escaped archive')
    raw=gzip.decompress(read_bytes(path))
    if not managed() and (len(raw) != record['bytes'] or _hash(raw) != record['sha256']):
        raise ApiArchiveError('Archive blob SHA/size mismatch')
    return raw

def materialize(value,root):
    if isinstance(value,dict) and set(value)=={'$api_archive_blob','encoding'}:
        return read_blob(value['$api_archive_blob'],root).decode('utf-8')
    if isinstance(value,dict):return {k:materialize(v,root) for k,v in value.items()}
    if isinstance(value,list):return [materialize(v,root) for v in value]
    return value

def read_record(path):
    path = Path(path)
    record = json.loads(read_bytes(path))
    if managed():
        body_path = path.with_name('request_body.json')
        if path.name == 'request.json' and record.get('body_deferred') and payload_exists(body_path):
            record.update(json.loads(read_bytes(body_path)))
        return record
    if not isinstance(record,dict) or record.get('record_sha256') != _hash(encoded(
            {key:value for key,value in record.items() if key!='record_sha256'}).encode()):
        raise ApiArchiveError('API archive record SHA mismatch')
    if path.name == 'request.json' and 'body_identity' in record:
        body_path = path.with_name('request_body.json')
        if payload_exists(body_path):
            body = read_record(body_path)
            body.pop('record_sha256')
            if _hash(encoded(body).encode()) != record['body_identity']:
                raise ApiArchiveError('Deferred request body identity changed')
            record.update(body)
    return record

def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    listing=sub.add_parser('list');listing.add_argument('--root',required=True);listing.add_argument('--agent')
    rebuild=sub.add_parser('rebuild');rebuild.add_argument('--root',required=True);rebuild.add_argument('--output',required=True)
    expand=sub.add_parser('materialize');expand.add_argument('--root',required=True)
    expand.add_argument('--record',required=True);expand.add_argument('--output',required=True)
    expand.add_argument('--wire',action='store_true',help='Restore full HTTP body bytes instead of parsed JSON')
    args=parser.parse_args();root=Path(args.root).resolve()
    if args.command=='list':
        from collections import Counter
        from harnessad.transport.request_index import iter_attempts
        rows=Counter((meta['agent'],meta['authority'],meta['service'],meta['status'])
            for meta in iter_attempts(root) if args.agent is None or meta['agent']==args.agent)
        print(encoded([dict(agent=a,authority=b,service=c,status=d,attempts=n) for (a,b,c,d),n in sorted(rows.items())]))
    elif args.command=='rebuild':
        from harnessad.transport.request_index import rebuild_index
        value=rebuild_index(root,args.output)
        print(encoded(dict(output=str(Path(args.output).resolve()),attempts=len(value['attempts']),identity=value['identity'])))
    else:
        path=Path(args.record).resolve()
        if not path.is_relative_to(root):raise ValueError('Record must belong to archive root')
        record=read_record(path)
        from harnessad.core.common import write_json
        output=Path(args.output)
        if output.exists():raise FileExistsError('Materialization requires a new output file')
        if args.wire:
            if record.get('raw_blob'):raw=read_blob(record['raw_blob'],root)
            elif record.get('wire_format')=='harness_encoded_v1':raw=encoded(materialize(record['body'],root)).encode()
            elif record.get('wire_format')=='none':raw=b''
            else:raise ValueError('Record has no restorable body')
            output.parent.mkdir(parents=True,exist_ok=True)
            with output.open('xb') as stream:stream.write(raw)
            os.chmod(output,0o600)
        else:write_json(args.output,materialize(record.get('body'),root))
        print(encoded(dict(output=str(Path(args.output).resolve()),credentials_restored=False,
            training_eligible=False,authority=record.get('metadata',{}).get('authority'))))

if __name__=='__main__':main()
