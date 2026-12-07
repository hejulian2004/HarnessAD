import argparse
from dataclasses import asdict
from pathlib import Path
import json
import logging
import os
import socket
import socketserver
import tempfile
import threading
import time
import uuid

from harnessad.core.common import (FrozenCodeChanged,digest,executable_path,
    immutable_json,read_json,sha,source_identity,write_json)
from harnessad.core.managed_runtime import worker_env
from harnessad.models.serving import durable_rpc
from harnessad.models.serving.lifecycle import launch_worker, watch_controller
from harnessad.models.serving.managed_jobs import jobs_root
from harnessad.models.serving.resident import stop_started_child
from harnessad.models.subclass_reference_cache import SubclassReferenceCache,SubclassScope
from harnessad.models.group_reference_cache import (GroupReferenceCache,GroupScope,ChildScope,
    members_value,PROTOCOL as GROUP_PROFILE_PROTOCOL)

PROTOCOL='subclass_reference_cache_rpc_v1'
GROUP_PROTOCOL='group_reference_cache_rpc_v1'
from harnessad.core.common import ROOT
from harnessad.layout import module_command
SELF=Path(__file__).resolve()
MAX_REQUEST_BYTES=8*1024**2
MAX_WORKERS=64
SLOW_SEARCH_SECONDS = 60
NUMERICAL_RESPONSE_TIMEOUT = 3 * 60 * 60
POLL_INTERVAL_SECONDS = 2
LOGGER = logging.getLogger(__name__)

class ReferenceCacheFailure(RuntimeError):
    pass

class ReferenceCacheOutcomeUnknown(ReferenceCacheFailure):
    pass

def seal(value):return dict(value,identity=digest(value))

def inside(base,path):
    value=Path(path).resolve()
    if not value.is_relative_to(Path(base).resolve()):raise ValueError('Cache job path escaped its registered directory')
    return value

def group_scope_value(value):
    names=set(GroupScope.__dataclass_fields__)
    if (not isinstance(value,dict) or set(value)!=names or type(value.get('generation')) is not int or value['generation']<1 or
            any(not isinstance(value[k],str) or not value[k].strip() for k in names-{'generation'})):
        raise ValueError('Invalid reference cache group token')
    return GroupScope(**value)

def scope_value(value):
    legacy={'engine_id','generation','campaign_id','subclass_id','manifest_identity'}
    names=set(ChildScope.__dataclass_fields__) if isinstance(value,dict) and 'group_id' in value else legacy
    if (not isinstance(value,dict) or set(value)!=names or type(value.get('generation')) is not int or value['generation']<1 or
            any(not isinstance(value[k],str) or not value[k].strip() for k in names-{'generation'})):
        raise ValueError('Invalid reference cache scope token')
    return (ChildScope if names!=legacy else SubclassScope)(**value)

def check_spec(spec):
    if spec.get('protocol') not in (PROTOCOL,GROUP_PROTOCOL):
        raise FrozenCodeChanged('Reference cache service specification changed')
    run = Path(spec['run']).resolve()
    config = read_json(inside(run, spec['config']))
    if spec.get('managed'):
        return config, read_json(spec['paper_plan']['path'])
    if 'paper_plan' not in spec:
        from harnessad.workflows.bugfix_resume import activate
        activate(run)
        return config, read_json(run/'plan.json')
    if spec['identity'] != digest({key: value for key, value in spec.items() if key != 'identity'}):
        raise FrozenCodeChanged('Paper reference cache specification changed')
    if digest(config) != spec['config_identity'] or source_identity() != spec['core_identity']:
        raise FrozenCodeChanged('Paper reference cache source or configuration changed')
    for item in (spec['paper_plan'], spec['profile']):
        if sha(inside(run, item['path'])) != item['sha256']:
            raise FrozenCodeChanged('Paper reference cache plan or profile changed')
    return config, read_json(spec['paper_plan']['path'])

class Backend:
    def __init__(self,spec,cache,plan):
        self.spec=spec;self.cache=cache;run=Path(spec['run']).resolve()
        self.managed = bool(spec.get('managed'))
        self.jobs = jobs_root(run) if self.managed else run/'cache_jobs'
        if not self.jobs.resolve().is_relative_to(run):raise ValueError('Cache job directory escaped its run')
        self.groups = None
        self.single_groups = {}
        if all('members' in group for group in plan['rounds']):
            self.groups={};children=[]
            for group in plan['rounds']:
                members=members_value([dict(subclass_id=child['category'],manifest_identity=child['manifest']['identity'])
                    for child in group['members']])
                key=(group['id'],group['manifest']['identity'])
                if not self.managed and (key in self.groups or any(registered[0]==key[0] for registered in self.groups)):
                    raise FrozenCodeChanged('Duplicate registered cache group identity')
                self.groups[key]=members;children.extend(members)
            self.allowed={(m['subclass_id'],m['manifest_identity']) for m in children}
        else:
            self.allowed={(b['category'],b['manifest']['identity']) for b in plan['rounds']}
            self.single_groups = {
                (item['id'], item['manifest']['identity']): [
                    {'subclass_id': item['category'], 'manifest_identity': item['manifest']['identity']},
                ]
                for item in plan['rounds'] if 'id' in item
            }
        self.roots=[Path(p).resolve() for p in spec['reference_roots']]
        self._status_lock=threading.Lock()
        self._search_lock = threading.Lock()
        self._active_searches = {}
        self._search_progress_at = 0.0
        self._status()

    def _status(self):
        with self._status_lock:
            value=self.cache.status()
            if self.spec.get('status_file'):
                try:write_json(self.spec['status_file'],dict(protocol=self.spec.get('protocol',PROTOCOL),
                    pid=os.getpid(),gpu=self.spec['gpu'],updated_at=time.time(),cache=value))
                except OSError:pass
            return value

    def _search_status(self, search_id):
        folder = durable_rpc.search_folder(self.jobs, search_id)
        with self._search_lock:
            clock = self._active_searches.get(search_id)
            if clock is not None:
                started, admitted = clock['started'], clock['admitted']
                progress_at = clock['progress_at'] if admitted is not None else self._search_progress_at
                now = time.monotonic()
                return dict(search_state='running', phase='queued' if admitted is None else 'computing',
                            queue_seconds=(now if admitted is None else admitted) - started,
                            compute_seconds=0.0 if admitted is None else now - admitted,
                            progress_at=max(started, progress_at))
        intent = durable_rpc.read_search_intent(folder)
        if intent['binding']['scope']['campaign_id'] != self.spec['request_identity']:
            raise FrozenCodeChanged('Durable search belongs to a different campaign')
        if durable_rpc.read_search_result(folder, intent) is not None:
            return dict(search_state='completed')
        return dict(search_state='unknown' if (folder / 'server_claim.json').is_file() else 'prepared')

    def dispatch(self,request):
        import numpy as np
        if not isinstance(request,dict) or (self.spec.get('token') is not None and request.get('token')!=self.spec['token']):
            raise PermissionError('Reference cache authentication failed')
        action=request.get('action')
        if action=='health':
            return dict(cache=self._status())
        if action == 'search_status':
            return self._search_status(request.get('search_id'))
        if action=='begin_group':
            if not isinstance(self.cache,GroupReferenceCache):raise ValueError('Group operations require a group cache profile')
            members=members_value(request.get('members'))
            binding = (request.get('group_id'), request.get('group_identity'))
            registered = self.single_groups if self.groups is None else self.groups
            if not self.managed and (request.get('campaign_id') != self.spec['request_identity'] or registered.get(binding) != members):
                raise FrozenCodeChanged('Reference cache group is outside the registered plan')
            value=self.cache.begin_group(request.get('group_id'),campaign_id=request['campaign_id'],
                group_identity=request.get('group_identity'),members=members)
            return dict(group_scope=asdict(value['group_scope']),
                child_scopes={name:asdict(scope) for name,scope in value['child_scopes'].items()},cache=self._status())
        if action=='seal_child':
            if not isinstance(self.cache,GroupReferenceCache):raise ValueError('Child operations require a group cache profile')
            return dict(receipt=self.cache.seal_child(scope_value(request.get('scope'))),cache=self._status())
        if action=='end_group':
            if not isinstance(self.cache,GroupReferenceCache):raise ValueError('Group operations require a group cache profile')
            return dict(receipt=self.cache.end_group(group_scope_value(request.get('group_scope'))),cache=self._status())
        if action=='begin':
            if self.groups is not None:raise FrozenCodeChanged('A v3 campaign requires registered group admission')
            if (request.get('campaign_id') != self.spec['request_identity']
                    or (request.get('subclass_id'), request.get('manifest_identity')) not in self.allowed):
                raise FrozenCodeChanged('Reference cache scope is outside the registered discovery plan')
            value=self.cache.begin_subclass(request['subclass_id'],campaign_id=request['campaign_id'],manifest_identity=request['manifest_identity'])
            return dict(scope=asdict(value),cache=self._status())
        if action=='end':
            if self.groups is not None:raise FrozenCodeChanged('A v3 campaign requires registered group closure')
            return dict(receipt=self.cache.end_subclass(scope_value(request.get('scope'))),cache=self._status())
        if action!='search':raise ValueError('Unknown reference cache operation')
        if self.managed:
            return self._managed_search(request)
        search_id = request.get('search_id')
        folder = durable_rpc.search_folder(self.jobs, search_id)
        intent = durable_rpc.read_search_intent(folder)
        public_request = {key: value for key, value in request.items() if key not in ('token', 'request_id')}
        if public_request != intent['request']:
            raise FrozenCodeChanged('Search does not match its durable prepared request')
        token=scope_value(request.get('scope'))
        if isinstance(token, ChildScope) and any(not request.get(key) for key in ('task_identity', 'snapshot_identity')):
            raise FrozenCodeChanged('Grouped search lacks a task and a reference snapshot')
        for name in ('task_identity','snapshot_identity'):
            if name in request and (not isinstance(request[name],str) or not request[name].strip()):
                raise ValueError('Invalid cache search '+name)
        if (token.campaign_id != self.spec['request_identity']
                or (token.subclass_id, token.manifest_identity) not in self.allowed):
            raise FrozenCodeChanged('Search token is outside the registered discovery plan')
        query=inside(self.jobs,request['query']);output=inside(self.jobs,request['output'])
        if query != folder / 'query.npz' or output != folder / 'distances.npz':
            raise FrozenCodeChanged('Search files do not belong to their durable request')
        shards=request.get('reference_shards')
        if not isinstance(shards,list) or not shards:raise ValueError('Reference cache needs authorized nonempty shards')
        for shard in shards:
            if (not isinstance(shard, dict) or set(shard) - {'path', 'sha256', 'count', 'id'} or (not {'path', 'sha256', 'count'} <= set(shard)) or (type(shard['count']) is not int) or (shard['count'] < 1) or (not isinstance(shard['sha256'], str))):
                raise ValueError('Invalid registered reference shard')
            path=Path(shard['path']).resolve()
            if not any(path.is_relative_to(root) for root in self.roots):
                raise ValueError('Reference shard escaped the registered run roots')
        if sha(query) != request['query_sha256']:
            raise FrozenCodeChanged('Durable search query checksum changed')
        with np.load(query,allow_pickle=False) as stored:
            if set(stored.files)!={'features'}:raise ValueError('Query file must contain only features')
            features=stored['features']
        if features.dtype!=np.dtype('float32') or features.ndim!=2 or not len(features) or not np.isfinite(features).all():
            raise ValueError('Reference query must be finite FP32 rows')
        if durable_rpc.search_binding(np.ascontiguousarray(features), request) != intent['binding']:
            raise FrozenCodeChanged('Durable search input binding changed')
        with self.cache._gate:self.cache._check(token)
        with durable_rpc.locked_job(folder):
            if (folder / 'server_claim.json').exists():
                return self._search_status(search_id)
            if output.exists() or (folder / 'server_result.json').exists():
                raise FrozenCodeChanged('Reference search result has no original server claim')
            clock = dict(started=time.monotonic(), admitted=None, progress_at=0.0)
            with self._search_lock:
                durable_rpc.search_claim(folder, intent, request['request_id'])
                self._active_searches[search_id] = clock

        def progress():
            with self._search_lock:
                now = time.monotonic()
                if clock['admitted'] is None:
                    clock['admitted'] = now
                clock['progress_at'] = self._search_progress_at = now

        try:
            if isinstance(self.cache,GroupReferenceCache):
                result,snapshot,timing=self.cache.search_with_status(
                    features, shards, scope=token, block=request['block'], on_progress=progress)
            else:
                with self.cache._work:
                    result=self.cache.nearest(features,shards,scope=token,block=request['block'],
                                              on_progress=progress)
                    snapshot=self.cache.status()
                admitted = clock['admitted']
                timing=dict(queue_seconds=admitted-clock['started'],compute_seconds=time.monotonic()-admitted)
            if result.dtype != np.float32 or result.shape != (len(features),) or not np.isfinite(result).all():
                raise ValueError('Invalid FP32 reference distances')
            durable_rpc.write_npz(output, distances=result)
            reply=dict(output_sha256=sha(output),query_sha256=request['query_sha256'],query_features=len(features),
                reference_features=snapshot['last_search']['reference_features'],cache_stats=snapshot['last_search'],
                slow_search=sum(timing.values()) >= SLOW_SEARCH_SECONDS, **timing)
            for name in ('task_identity','snapshot_identity'):
                if name in request:reply[name]=request[name]
            durable_rpc.publish_search_result(folder, intent, request['request_id'], reply)
            progress()
            self._status()
            return reply
        finally:
            with self._search_lock:
                del self._active_searches[search_id]

    def _managed_search(self, request):
        import numpy as np

        query, output = (inside(self.jobs, request[key]) for key in ('query', 'output'))
        shards = request['reference_shards']
        with np.load(query, allow_pickle=False) as stored:
            features = stored['features']
        result, snapshot, timing = self.cache.search_with_status(
            features, shards, scope=scope_value(request['scope']), block=request['block'])
        reply = dict(query_features=len(features), reference_features=snapshot['last_search']['reference_features'],
                     cache_stats=snapshot['last_search'], **timing)
        durable_rpc.write_npz(output, distances=result)
        write_json(output.with_suffix('.json'), reply)
        self._status()
        return reply

class BoundedServer(socketserver.ThreadingMixIn,socketserver.UnixStreamServer):
    request_queue_size=64
    daemon_threads=True
    def __init__(self,address,handler,backend,max_workers=MAX_WORKERS):
        if type(max_workers) is not int or max_workers<1:raise ValueError('Cache worker bound must be positive')
        self.backend=backend;self.slots=threading.BoundedSemaphore(max_workers)
        self.active=0;self.peak=0;self.count_lock=threading.Lock()
        super().__init__(address,handler)
    def process_request(self,request,address):
        self.slots.acquire()
        with self.count_lock:self.active+=1;self.peak=max(self.peak,self.active)
        try:super().process_request(request,address)
        except BaseException:
            self._released();raise
    def _released(self):
        with self.count_lock:self.active-=1
        self.slots.release()
    def process_request_thread(self,request,address):
        try:super().process_request_thread(request,address)
        finally:self._released()

class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        started=time.monotonic();request_id=None
        try:
            raw=self.rfile.readline(MAX_REQUEST_BYTES+1)
            if len(raw)>MAX_REQUEST_BYTES or not raw.endswith(b'\n'):raise ValueError('Reference cache request too large or incomplete')
            request=json.loads(raw)
            if not isinstance(request,dict):raise ValueError('Reference cache request must be an object')
            request_id=request.get('request_id')
            value=self.server.backend.dispatch(request)
            spec=self.server.backend.spec
            reply=dict(value,status='ok',request_id=request_id,pid=os.getpid(),gpu=spec['gpu'],
                gpu_uuid=spec['gpu_uuid'],seconds=time.monotonic()-started)
        except BaseException as exc:
            reply=dict(status='error',request_id=request_id,error=type(exc).__name__,message=str(exc)[:1000])
        try:self.wfile.write(json.dumps(reply,allow_nan=False).encode()+b'\n')
        except (BrokenPipeError,ConnectionResetError):pass

def serve(spec_path):
    watch_controller()
    spec=read_json(spec_path);_,plan=check_spec(spec)
    if not spec.get('managed') and os.environ.get('CUDA_VISIBLE_DEVICES')!=spec['gpu_uuid']:raise FrozenCodeChanged('Reference cache GPU placement changed')
    profile=read_json(spec['profile']['path'])
    if not spec.get('managed') and profile.get('physical_gpu_index') != spec['gpu']:
        raise FrozenCodeChanged('Reference cache profile GPU placement changed')
    grouped=profile.get('protocol')==GROUP_PROFILE_PROTOCOL
    if (spec['protocol']==GROUP_PROTOCOL)!=grouped:raise FrozenCodeChanged('Reference cache protocol/profile mismatch')
    local_profile = dict(profile, device='cuda:0')
    cache=(GroupReferenceCache if grouped else SubclassReferenceCache).from_profile(local_profile)
    backend=Backend(spec,cache,plan)
    import shutil
    import signal
    sock_path = Path(spec['socket'])
    try:
        with BoundedServer(spec['socket'],Handler,backend) as server:
            os.chmod(spec['socket'],0o600)
            signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=server.shutdown, daemon=True).start())
            write_json(Path(spec_path).with_suffix('.ready.json'),dict(pid=os.getpid(),gpu=spec['gpu'],protocol=spec['protocol']))
            server.serve_forever(.25)
    finally:
        sock_path.unlink(missing_ok=True)
        if sock_path.parent.name.startswith('harnessad-sock-'):
            shutil.rmtree(sock_path.parent, ignore_errors=True)

def rpc(spec, request, timeout=1800, *, response_timeout=None):
    request_id=uuid.uuid4().hex;sent=False
    try:
        with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as stream:
            stream.settimeout(timeout);stream.connect(spec['socket'])
            message=dict(request,token=spec.get('token'),request_id=request_id)
            encoded=json.dumps(message,allow_nan=False).encode()+b'\n'
            if len(encoded)>MAX_REQUEST_BYTES:raise ValueError('Reference cache request exceeds protocol size')
            sent=True;stream.sendall(encoded)
            if response_timeout is not None:
                stream.settimeout(response_timeout)
            with stream.makefile('rb') as reader:raw=reader.readline(MAX_REQUEST_BYTES+1)
            if not raw or len(raw)>MAX_REQUEST_BYTES or not raw.endswith(b'\n'):raise ValueError('Missing or incomplete reference cache reply')
            result=json.loads(raw)
            if not isinstance(result,dict):raise ValueError('Reference cache reply must be an object')
            if result.get('request_id') is not None and result.get('request_id')!=request_id:
                raise ValueError('Reference cache reply identity mismatch')
            if not spec.get('managed') and result.get('request_id')!=request_id:
                raise ValueError('Reference cache reply identity mismatch')
    except (OSError,ValueError,EOFError) as exc:
        if sent:raise ReferenceCacheOutcomeUnknown('Local reference cache lost its reply after send') from exc
        raise ReferenceCacheFailure('Reference cache unavailable before send') from exc
    if result.get('status')!='ok':
        if result.get('error')=='FrozenCodeChanged':raise FrozenCodeChanged('Reference cache rejected changed scope or evidence: '+result.get('message',''))
        raise ReferenceCacheFailure('Reference cache '+result.get('error','failure')+': '+result.get('message',''))
    return result

class Client:
    def __init__(self, spec, timeout=1800, *, work_timeout=NUMERICAL_RESPONSE_TIMEOUT):
        self.spec = spec
        self.timeout = timeout
        self.work_timeout = work_timeout
        if not spec.get('managed') and not (Path(spec['run'])/'cache_jobs').resolve().is_relative_to(Path(spec['run']).resolve()):
            raise ValueError('Cache client job directory escaped its run')
    def health(self):return rpc(self.spec,dict(action='health'),self.timeout)
    def begin(self,subclass_id,*,campaign_id,manifest_identity):
        return rpc(self.spec,dict(action='begin',subclass_id=subclass_id,campaign_id=campaign_id,manifest_identity=manifest_identity),self.timeout)['scope']
    def end(self, scope):
        return rpc(self.spec, dict(action='end', scope=scope), self.timeout,
                   response_timeout=self.work_timeout)['receipt']
    def begin_group(self,group_id,*,campaign_id,group_identity,members):
        value=rpc(self.spec,dict(action='begin_group',group_id=group_id,campaign_id=campaign_id,
            group_identity=group_identity,members=members),self.timeout)
        return dict(group_scope=value['group_scope'],child_scopes=value['child_scopes'])
    def seal_child(self,scope):return rpc(self.spec,dict(action='seal_child',scope=scope),self.timeout)['receipt']
    def end_group(self, group_scope):
        return rpc(self.spec, dict(action='end_group', group_scope=group_scope), self.timeout,
                   response_timeout=self.work_timeout)['receipt']

    def search_status(self, search_id, *, timeout=None):
        return rpc(self.spec, dict(action='search_status', search_id=search_id),
                   self.timeout if timeout is None else timeout)

    def search(self,query,reference_shards,scope,block=2048,*,task_identity=None,snapshot_identity=None):
        import numpy as np
        if scope_value(scope).campaign_id != self.spec['request_identity']:
            raise FrozenCodeChanged('Reference search scope belongs to a different campaign')
        query=np.asarray(query)
        if query.dtype!=np.dtype('float32') or query.ndim!=2 or not len(query) or not np.isfinite(query).all():
            raise ValueError('Cache client query must be finite FP32 rows')
        query = np.ascontiguousarray(query)
        request=dict(action='search',reference_shards=reference_shards,scope=scope,block=block)
        for name,value in (('task_identity',task_identity),('snapshot_identity',snapshot_identity)):
            if value is not None:
                if not isinstance(value,str) or not value.strip():raise ValueError('Invalid cache search '+name)
                request[name]=value
        if 'group_id' in scope and (task_identity is None or snapshot_identity is None):
            raise ValueError('Grouped reference search needs a task and reference snapshot')
        binding = durable_rpc.search_binding(query, request)
        search_id = digest(binding)
        folder = durable_rpc.search_folder(Path(self.spec['run']).resolve() / 'cache_jobs', search_id)
        with durable_rpc.locked_job(folder):
            dispatch = not (folder / 'prepared.json').exists()
            if dispatch:
                source, output = folder / 'query.npz', folder / 'distances.npz'
                if output.exists() or (folder / 'server_claim.json').exists():
                    raise FrozenCodeChanged('Durable search has evidence without its prepared request')
                durable_rpc.write_npz(source, features=query)
                request.update(search_id=search_id, query=str(source), query_sha256=sha(source), output=str(output))
                intent = durable_rpc.prepare_search(folder, binding, request)
            else:
                intent = durable_rpc.read_search_intent(folder)
                if intent['binding'] != binding:
                    raise FrozenCodeChanged('Repeated reference search input changed')
        started = time.monotonic()
        if dispatch:
            try:
                rpc(self.spec, request, min(self.timeout, SLOW_SEARCH_SECONDS))
            except ReferenceCacheOutcomeUnknown:
                pass
        warned = False
        last_progress = started
        while True:
            recovered = durable_rpc.read_search_result(folder, intent)
            if recovered is not None:
                distances, reply = recovered
                path = folder / 'result.json'
                record = dict(request_identity=intent['request_identity'], reply=reply)
                with durable_rpc.locked_job(folder):
                    if path.exists() and read_json(path) != record:
                        raise FrozenCodeChanged('Reference search client receipt changed')
                    immutable_json(path, record)
                if not dispatch:
                    reply = dict(reply, queue_seconds=0.0, compute_seconds=0.0,
                                 reused_search=dict(search_id=search_id, request_identity=intent['request_identity'],
                                                    server_result_sha256=sha(folder / 'server_result.json')))
                return distances, reply
            now = time.monotonic()
            try:
                status = self.search_status(search_id, timeout=min(5, self.timeout))
            except ReferenceCacheFailure:
                break
            if status['search_state'] == 'unknown':
                break
            if status['search_state'] == 'completed':
                continue
            if status['search_state'] == 'running':
                last_progress = max(last_progress, status['progress_at'])
            now = time.monotonic()
            remaining = min(self.timeout - (now - last_progress), self.work_timeout - (now - started))
            if remaining <= 0:
                break
            if not warned and now - started >= SLOW_SEARCH_SECONDS:
                LOGGER.warning('DINO search %s exceeded %s seconds (%s; queue %.1fs, compute %.1fs)',
                               search_id, SLOW_SEARCH_SECONDS, status.get('phase', status['search_state']),
                               status.get('queue_seconds', 0.), status.get('compute_seconds', 0.))
                warned = True
            time.sleep(min(POLL_INTERVAL_SECONDS, remaining))
        self._mark_unknown(folder, intent)
        raise ReferenceCacheOutcomeUnknown(f'Local reference search {search_id} has no verified result; it was not resent')

    def search_managed(self, query, reference_shards, scope, folder, block=2048):
        import numpy as np

        output = folder / 'search.npz'
        receipt = output.with_suffix('.json')
        if not receipt.is_file():
            source = folder / 'search-query.npz'
            durable_rpc.write_npz(source, features=query)
            try:
                rpc(self.spec, dict(action='search', reference_shards=reference_shards, scope=scope,
                                    block=block, query=str(source), output=str(output)), self.timeout,
                    response_timeout=self.work_timeout)
            except ReferenceCacheOutcomeUnknown:
                if not receipt.is_file():
                    raise
        with np.load(output, allow_pickle=False) as stored:
            distances = stored['distances']
        return distances, read_json(receipt)

    @staticmethod
    def _mark_unknown(folder, intent):
        with durable_rpc.locked_job(folder):
            immutable_json(folder / 'unknown_outcome.json', dict(
                automatic_retry=False, request_identity=intent['request_identity'],
                search_id=intent['request']['search_id'], prepared_identity=intent['identity']))

def start(run, folder, config, profile, placement, *, reference_roots=None,
          config_path=None, paper_plan=None, request_identity=None, managed=False):
    run=Path(run).resolve();folder=Path(folder).resolve();folder.mkdir(parents=True,exist_ok=True)
    if request_identity is None:
        request_identity = read_json(run / 'request.json')['identity']
    config_path = inside(run, config_path if config_path is not None else run / 'config.json')
    profile_value=read_json(profile) if isinstance(profile,(str,Path)) else profile
    if not managed and profile_value.get('physical_gpu_index')!=placement['index']:raise FrozenCodeChanged('Cache profile GPU placement differs')
    profile_path=folder/'profile.json';immutable_json(profile_path,profile_value)
    asset = next(a for a in config['assets'].values()
                 if a['family']=='anomalydino' and a.get('mode')!='precomputed')
    protocol=GROUP_PROTOCOL if profile_value.get('protocol')==GROUP_PROFILE_PROTOCOL else PROTOCOL
    sock_dir = Path(tempfile.mkdtemp(prefix='harnessad-sock-'))
    value = dict(protocol=protocol,run=str(run),config=str(config_path),
        request_identity=request_identity,profile=dict(path=str(profile_path)),
        reference_roots=[str(Path(root).resolve()) for root in (reference_roots or [run.parent])],
        gpu=placement['index'],gpu_uuid=placement['uuid'],
        status_file=str(folder/'cache_status.json'),
        token=uuid.uuid4().hex,socket=str(sock_dir/'reference-cache.sock'))
    if paper_plan is not None:
        plan = inside(run, paper_plan)
        value['paper_plan'] = dict(path=str(plan))
    if managed:
        value.update(managed=True, identity=request_identity)
        spec = value
    else:
        value.update(config_identity=digest(config), core_identity=source_identity(), files={str(SELF):sha(SELF)})
        value['profile']['sha256'] = sha(profile_path)
        if paper_plan is not None:
            value['paper_plan']['sha256'] = sha(plan)
        spec = seal(value)
    spec_path=folder/'cache.spec.json';immutable_json(spec_path,spec);os.chmod(spec_path,0o600)
    command=module_command('harnessad.models.serving.reference_cache','serve','--spec',spec_path,python=executable_path(asset['python']))
    env=worker_env(dict(os.environ,CUDA_VISIBLE_DEVICES=placement['uuid'],CUDA_DEVICE_ORDER='PCI_BUS_ID'))
    with (folder/'cache.log').open('ab',buffering=0) as log:
        child=launch_worker(command,cwd=ROOT,env=env,log=log,managed=managed)
    try:
        launched=dict(spec,pid=child.pid,command=command,spec_file=str(spec_path))
        write_json(folder/'cache.launch.json',launched);os.chmod(folder/'cache.launch.json',0o600)
        deadline=time.monotonic()+180
        while time.monotonic()<deadline:
            if child.poll() is not None:raise ReferenceCacheFailure('Reference cache service exited during startup')
            if Path(spec['socket']).exists():
                try:
                    Client(launched,timeout=3).health()
                    if managed:
                        launched['_process'] = child
                    return launched
                except (OSError,ReferenceCacheFailure):pass
            time.sleep(.25)
        raise ReferenceCacheFailure('Reference cache service startup timed out')
    except BaseException:
        stop_started_child(child)
        raise

def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('command',choices=('serve',));parser.add_argument('--spec',required=True)
    args=parser.parse_args();serve(args.spec)

if __name__=='__main__':main()
