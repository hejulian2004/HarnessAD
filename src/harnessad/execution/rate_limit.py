from collections import deque
from contextlib import contextmanager
from datetime import timezone
from email.utils import parsedate_to_datetime
import math
import threading
import time
import urllib.error

from harnessad.execution.pipeline_transport import PipelineStopped

class Until429Gate:
    retry_rate_limits = True

    def __init__(self, state, *, clock=time.monotonic, wall_clock=time.time, fallback_seconds=1.0):
        if fallback_seconds <= 0 or not math.isfinite(fallback_seconds):
            raise ValueError('Positive finite rate-limit fallback required')
        self.state = state
        self.condition = threading.Condition(state.lock)
        self.queue = deque()
        self.clock, self.wall_clock = clock, wall_clock
        self.fallback_seconds = fallback_seconds
        self.deadline = 0.0
        self.generation = 0
        self.rate_state = 'open'
        self.rate_limits = 0
        self.strikes = 0
        self.probe = None
        self.admission_check = None
        state.rate_gate = self

    def snapshot(self):
        with self.condition:
            return dict(api_dispatch_mode='until_429', api_rate_state=self.rate_state,
                api_cooldown_remaining=max(0.0, self.deadline-self.clock()),
                api_rate_limits=self.rate_limits)

    def _check_admission(self):
        from harnessad.inspection.errors import check_dispatch_health
        check_dispatch_health()
        if self.admission_check is not None:
            self.admission_check()

    def _delay(self, error):
        raw = (error.headers or {}).get('Retry-After')
        if raw is not None:
            try:
                delay = float(raw)
                if math.isfinite(delay) and delay >= 0:
                    return delay
            except (TypeError, ValueError):
                pass
            try:
                date = parsedate_to_datetime(raw)
                if date.tzinfo is None:
                    date = date.replace(tzinfo=timezone.utc)
                return max(0.0, date.timestamp()-self.wall_clock())
            except (TypeError, ValueError, OverflowError, AttributeError):
                pass
        return min(60.0, self.fallback_seconds * 2**min(self.strikes, 10))

    def _ready(self):
        return self.rate_state == 'open' or (self.rate_state == 'cooldown' and self.clock() >= self.deadline)

    @contextmanager
    def attempt(self, request_id, attempt):
        state = self.state
        ticket = object()
        queued = backpressured = admitted = False
        probe_generation = None
        with self.condition:
            try:
                self._check_admission()
                if self.queue or not self._ready():
                    while len(self.queue) >= state.queue_limit:
                        if not backpressured:
                            state.admission_wait += 1
                            backpressured = True
                            state.stage('api_admission_wait')
                        if state.stop.is_set():
                            raise PipelineStopped()
                        self._check_admission()
                        self.condition.wait(.1)
                    if backpressured:
                        state.admission_wait -= 1
                        backpressured = False
                    self.queue.append(ticket)
                    queued = True
                    state.waiting_api += 1
                    state.queue_peak = max(state.queue_peak, state.waiting_api)
                    state.stage('api_wait')
                    while self.queue[0] is not ticket or not self._ready():
                        if state.stop.is_set():
                            raise PipelineStopped()
                        self._check_admission()
                        self.condition.wait(.1)
                    self.queue.popleft()
                    queued = False
                    state.waiting_api -= 1
                if state.stop.is_set():
                    raise PipelineStopped()
                state.active_api += 1
                admitted = True
                self._check_admission()
                if self.rate_state == 'cooldown':
                    self.rate_state = 'probe'
                    self.probe = ticket
                    probe_generation = self.generation
            except BaseException:
                if queued:
                    self.queue.remove(ticket)
                    state.waiting_api -= 1
                if backpressured:
                    state.admission_wait -= 1
                if admitted:
                    state.active_api -= 1
                state.stage('local')
                self.condition.notify_all()
                raise
            state.started += 1
            state.peak_api = max(state.peak_api, state.active_api)
            state.stage('api_inflight')
            state.record_attempt_event(dict(event='start', time=time.time(), request_id=request_id, attempt=attempt,
                inflight=state.active_api, limit=None, queued=state.waiting_api, queue_limit=state.queue_limit,
                pipeline_identity=state.identity, **self.snapshot()))
            self.condition.notify_all()
        failure = None
        try:
            yield
        except BaseException as error:
            failure = error
            raise
        finally:
            with self.condition:
                if isinstance(failure, urllib.error.HTTPError) and failure.code == 429:
                    delay = self._delay(failure)
                    self.strikes += 1
                    self.rate_limits += 1
                    self.generation += 1
                    self.deadline = max(self.deadline, self.clock()+delay)
                    self.rate_state = 'cooldown'
                    self.probe = None
                    state.record_attempt_event(dict(event='rate_limit', time=time.time(), request_id=request_id,
                        attempt=attempt, retry_after_seconds=delay, generation=self.generation,
                        pipeline_identity=state.identity, **self.snapshot()))
                elif self.probe is ticket and probe_generation == self.generation:
                    self.probe = None
                    self.rate_state = 'open'
                    self.strikes = 0
                state.active_api -= 1
                state.finished += 1
                state.failed += int(failure is not None)
                state.stage('local')
                state.record_attempt_event(dict(event='finish', time=time.time(), request_id=request_id, attempt=attempt,
                    error=type(failure).__name__ if failure is not None else None,
                    http_status=getattr(failure, 'code', None), inflight=state.active_api, limit=None,
                    queued=state.waiting_api, queue_limit=state.queue_limit, pipeline_identity=state.identity,
                    **self.snapshot()))
                self.condition.notify_all()
