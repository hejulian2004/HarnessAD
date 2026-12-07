from collections import Counter,deque
from contextlib import contextmanager
import http.client
import json
import os
from pathlib import Path
import threading
import time
import urllib.error
import urllib.request
import uuid
from harnessad.transport.api import FlashClient as OriginalFlashClient
from harnessad.core.common import digest, encoded, write_json
from harnessad.core.task_response_buffer import stage_bytes

class PipelineStopped(BaseException):pass

class PipelineState:
    def __init__(self,folder,api_limit=14,episode_window=128,identity=None):
        self.folder=Path(folder);self.api_limit=api_limit;self.episode_window=episode_window;self.scheduler_workers=min(32,episode_window) if api_limit is None else api_limit;self.identity=identity
        self.lock=threading.RLock();self.tasks={};self.local=threading.local();self.stop=threading.Event()
        self.active_api=0;self.waiting_api=0;self.peak_api=0;self.started=0;self.finished=0;self.failed=0
        self.events=deque();self.writer=None;self.closed=False
        self.buffer_tasks=False
        self.cached_episodes=set()

    def stage(self,value,family=None):
        with self.lock:
            task=self.tasks.get(threading.get_ident())
            if task is not None:task.update(stage=value,family=family)

    @contextmanager
    def episode(self,sample_id):
        with self.lock:self.tasks[threading.get_ident()]=dict(sample_id=sample_id,stage='local',family=None)
        try:yield
        finally:
            with self.lock:self.tasks.pop(threading.get_ident(),None)

    def snapshot(self):
        with self.lock:
            stages=Counter(t['stage'] for t in self.tasks.values())
            families={}
            for t in self.tasks.values():
                if t.get('family'):
                    group=families.setdefault(t['family'],dict(waiting=0,running=0))
                    if t['stage']=='tool_wait':group['waiting']+=1
                    elif t['stage']=='tool_run':group['running']+=1
            return dict(pid=os.getpid(),identity=self.identity,updated_at=time.time(),running=not self.closed,
                api_limit=self.api_limit,api_inflight=self.active_api,api_waiting=self.waiting_api,api_peak=self.peak_api,
                attempts_started=self.started,attempts_finished=self.finished,attempts_failed=self.failed,
                episode_window=self.episode_window,active_episodes=len(self.tasks),stages=dict(stages),tools=families)

    def flush(self):
        self.folder.mkdir(parents=True,exist_ok=True)
        write_json(self.folder/'pipeline_status.json',self.snapshot())
        with self.lock:
            events=list(self.events);self.events.clear()
        if events:
            with (self.folder/'pipeline_api_attempts.jsonl').open('a') as stream:
                for event in events:stream.write(json.dumps(event)+'\n')

    def record_attempt_event(self, event):
        if self.buffer_tasks:
            path = self.folder / 'pipeline_attempts' / (digest(event) + '.json')
            if stage_bytes(path, (encoded(event) + '\n').encode()):
                return
        self.events.append(event)

    def start_writer(self):
        def run():
            while not self.stop.wait(1):self.flush()
            self.flush()
        self.writer=threading.Thread(target=run,name='pipeline-telemetry',daemon=True);self.writer.start()

    def close(self):
        with self.lock:self.closed=True
        self.stop.set()
        if self.writer:self.writer.join(timeout=10)
        else:self.flush()

class HttpGate:
    def __init__(self,state):
        self.state=state;self.condition=threading.Condition(state.lock);self.queue=deque()

    @contextmanager
    def attempt(self,request_id,attempt):
        from harnessad.inspection.errors import check_dispatch_health
        ticket=object();state=self.state
        with self.condition:
            check_dispatch_health()
            self.queue.append(ticket);state.waiting_api+=1;state.stage('api_wait')
            try:
                while self.queue[0] is not ticket or state.active_api>=state.api_limit:
                    check_dispatch_health()
                    if state.stop.is_set():raise PipelineStopped()
                    self.condition.wait(.5)
                if state.stop.is_set():raise PipelineStopped()
                check_dispatch_health()
            except BaseException:
                self.queue.remove(ticket);state.waiting_api-=1;self.condition.notify_all();raise
            self.queue.popleft();state.waiting_api-=1;state.active_api+=1;state.started+=1
            state.peak_api=max(state.peak_api,state.active_api);state.stage('api_inflight')
            state.record_attempt_event(dict(event='start',time=time.time(),request_id=request_id,attempt=attempt,
                                     inflight=state.active_api,limit=state.api_limit))
            self.condition.notify_all()
        error=None
        try:yield
        except BaseException as exc:error=type(exc).__name__;raise
        finally:
            with self.condition:
                state.active_api-=1;state.finished+=1;state.failed+=int(error is not None);state.stage('local')
                state.record_attempt_event(dict(event='finish',time=time.time(),request_id=request_id,attempt=attempt,
                                         error=error,inflight=state.active_api,limit=state.api_limit))
                self.condition.notify_all()

class PipelinedFlashClient(OriginalFlashClient):
    gate=None

    def _complete_transport(self,messages,tools,request_id, *, tool_choice=None):
        from harnessad.core.policy import validate_tool_contracts
        validate_tool_contracts(tools)
        from harnessad.core.prompt_language import messages_english
        messages_english(messages)
        from harnessad.transport.preflight import connection_settings
        cfg=self.config;key,base=connection_settings(cfg)
        prices_known=cfg.get('input_cny_per_million') is not None and cfg.get('output_cny_per_million') is not None
        if not prices_known and not self.unpriced_smoke_calls and not self.unpriced_campaign:
            raise ValueError('Configure prices or explicit unpriced authorization')
        self.budget.admit()
        from harnessad.transport.readonly import request_body,output_reservation_tokens
        body = request_body(cfg, messages, tools, tool_choice)
        from harnessad.transport.responses import ENDPOINT_SUFFIX,normalize_response
        request=urllib.request.Request(base.rstrip('/')+ENDPOINT_SUFFIX,data=encoded(body).encode(),
            headers={'Content-Type':'application/json','Authorization':'Bearer '+key,'X-Request-ID':request_id})
        from harnessad.transport.openai_sdk import build_opener
        opener=build_opener()
        if self.gate is None:raise RuntimeError('HTTP gate not installed')
        attempt = failures = 0
        while True:
            billing_id=request_id+':'+str(attempt)+':'+uuid.uuid4().hex
            audit=self.archive.prepare(request,request_id,attempt,billing_id,secrets=(key,))
            try:
                with self.gate.attempt(request_id,attempt):
                    if prices_known:
                        from harnessad.transport.api import reservation_input_price
                        reservation=(len(encoded(body).encode())*reservation_input_price(cfg)+
                                     output_reservation_tokens(cfg)*cfg['output_cny_per_million'])/1e6
                        self.budget.reserve(billing_id,reservation)
                    elif self.unpriced_campaign:self.budget.reserve_authorized_unpriced(billing_id)
                    else:self.budget.reserve_unpriced_smoke(billing_id,self.unpriced_smoke_calls)
                    value=normalize_response(audit.open_json(opener,request,cfg['timeout']))
                self.budget.record(billing_id,value,cfg)
                if not value.get('choices'):raise ValueError('API returned no choices')
                return value
            except urllib.error.HTTPError as exc:
                if exc.code == 429 and getattr(self.gate,'retry_rate_limits',False):
                    attempt += 1
                    continue
                if exc.code not in (429,500,502,503,504) or failures>=cfg['retries']:
                    from harnessad.transport.api import http_failure
                    raise http_failure(exc,audit,(key,base)) from None
            except (urllib.error.URLError,TimeoutError,ConnectionError,http.client.HTTPException) as exc:
                if getattr(self,'fail_on_unknown_outcome',False):
                    from harnessad.transport.durable import UnknownRequestOutcome
                    raise UnknownRequestOutcome('API transport outcome is unknown; retry is blocked') from exc
                if failures>=cfg['retries']:raise RuntimeError('API transport failed after retries') from None
            except BaseException as exc:
                audit.not_sent(exc)
                raise
            failures += 1
            attempt += 1
            time.sleep(min(2**(failures-1),8))

def install_transport(state):
    import harnessad.transport.api
    import harnessad.inspection.runtime
    PipelinedFlashClient.gate=HttpGate(state)
    harnessad.transport.api.FlashClient=PipelinedFlashClient
    harnessad.inspection.runtime.FlashClient=PipelinedFlashClient

def install_tool_tracking(plan,state):
    from harnessad.models.serving.gpu_pool import FamilyPool, PoolRegistry, rpc
    class TrackedFamilyPool(FamilyPool):
        def __init__(self,specs,family):super().__init__(specs);self.family=family
        def predict(self,model_id,image,output,source=None,dataset_isolation=None):
            started=time.monotonic();state.stage('tool_wait',self.family)
            spec=self.queue.get(timeout=1800)
            try:
                waited=time.monotonic()-started;state.stage('tool_run',self.family)
                request=dict(model_id=model_id,image=str(image),output=str(output))
                if source is not None:
                    request.update(source=source,dataset_isolation=dataset_isolation or {})
                result=rpc(spec,request)
                return dict(result,queue_seconds=waited)
            finally:self.queue.put(spec);state.stage('local')
    PoolRegistry.pools={family:TrackedFamilyPool(specs,family) for family,specs in plan['workers'].items()}
