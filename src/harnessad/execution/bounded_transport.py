from collections import deque
from contextlib import contextmanager
import threading
import time
from harnessad.execution.pipeline_transport import PipelineState as BaseState, PipelinedFlashClient as BaseClient, PipelineStopped, install_tool_tracking

class PipelineState(BaseState):
    def __init__(self,folder,api_limit=14,episode_window=22,identity=None,queue_limit=8):
        super().__init__(folder,api_limit,episode_window,identity)
        if type(queue_limit) is not int or queue_limit<1:raise ValueError('Positive queue limit required')
        if api_limit is not None and episode_window>api_limit+queue_limit:raise ValueError('Episode window exceeds bounded request capacity')
        self.queue_limit=queue_limit;self.queue_peak=0;self.admission_wait=0

    def snapshot(self):
        with self.lock:
            return dict(super().snapshot(),api_queue_limit=self.queue_limit,api_queue_peak=self.queue_peak,
                        api_admission_wait=self.admission_wait,
                        **(self.rate_gate.snapshot() if hasattr(self,'rate_gate') else {}))

class HttpGate:
    def __init__(self,state):
        self.state=state;self.condition=threading.Condition(state.lock);self.queue=deque();self.admission_check=None

    def _check_admission(self):
        from harnessad.inspection.errors import check_dispatch_health
        check_dispatch_health()
        if self.admission_check is not None:self.admission_check()

    @contextmanager
    def attempt(self,request_id,attempt):
        ticket=object();state=self.state;queued=False;backpressured=False;admitted=False
        with self.condition:
            try:
                self._check_admission()
                if self.queue or state.active_api>=state.api_limit:
                    while len(self.queue)>=state.queue_limit:
                        if not backpressured:
                            state.admission_wait+=1;backpressured=True;state.stage('api_admission_wait')
                        if state.stop.is_set():raise PipelineStopped()
                        self._check_admission()
                        self.condition.wait(.1)
                    if backpressured:state.admission_wait-=1;backpressured=False
                    self.queue.append(ticket);queued=True;state.waiting_api+=1
                    state.queue_peak=max(state.queue_peak,state.waiting_api);state.stage('api_wait')
                    while self.queue[0] is not ticket or state.active_api>=state.api_limit:
                        if state.stop.is_set():raise PipelineStopped()
                        self._check_admission()
                        self.condition.wait(.1)
                    self.queue.popleft();queued=False;state.waiting_api-=1
                if state.stop.is_set():raise PipelineStopped()
                state.active_api+=1;admitted=True
                self._check_admission()
            except BaseException:
                if queued:self.queue.remove(ticket);state.waiting_api-=1
                if backpressured:state.admission_wait-=1
                if admitted:state.active_api-=1
                state.stage('local')
                self.condition.notify_all();raise
            state.started+=1;state.peak_api=max(state.peak_api,state.active_api)
            state.stage('api_inflight')
            state.record_attempt_event(dict(event='start',time=time.time(),request_id=request_id,attempt=attempt,
                inflight=state.active_api,limit=state.api_limit,queued=state.waiting_api,queue_limit=state.queue_limit,
                pipeline_identity=state.identity))
            self.condition.notify_all()
        error=None
        try:yield
        except BaseException as exc:error=type(exc).__name__;raise
        finally:
            with self.condition:
                state.active_api-=1;state.finished+=1;state.failed+=int(error is not None);state.stage('local')
                state.record_attempt_event(dict(event='finish',time=time.time(),request_id=request_id,attempt=attempt,error=error,
                    inflight=state.active_api,limit=state.api_limit,queued=state.waiting_api,queue_limit=state.queue_limit,
                    pipeline_identity=state.identity))
                self.condition.notify_all()

class PipelinedFlashClient(BaseClient):gate=None

def install_transport(state):
    import harnessad.transport.api
    import harnessad.inspection.runtime
    PipelinedFlashClient.gate=HttpGate(state)
    harnessad.transport.api.FlashClient=PipelinedFlashClient
    harnessad.inspection.runtime.FlashClient=PipelinedFlashClient
