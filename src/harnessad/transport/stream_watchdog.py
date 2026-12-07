import math
import os
from pathlib import Path
import threading
import time

from harnessad.core.common import encoded, immutable_json, write_json
from harnessad.core.task_response_buffer import active_response_buffer

PROTOCOL = 'stream_no_byte_diagnostic_v1'
DIAGNOSTIC_AFTER_SECONDS = 30.0

_TRACE_PHASES = {}
for _family in ('connection', 'http_proxy', 'proxy'):
    for _operation, _active, _done in (
        ('connect_tcp', 'connecting_tcp', 'tcp_connected'),
        ('connect_unix_socket', 'connecting_socket', 'socket_connected'),
        ('start_tls', 'tls_handshake', 'tls_connected'),
    ):
        _TRACE_PHASES[f'{_family}.{_operation}.started'] = _active
        _TRACE_PHASES[f'{_family}.{_operation}.complete'] = _done
        _TRACE_PHASES[f'{_family}.{_operation}.failed'] = _active
for _family in ('http11', 'http2'):
    for _operation, _active, _done in (
        ('send_request_headers', 'uploading_request_headers', 'request_headers_sent'),
        ('send_request_body', 'uploading_request_body', 'awaiting_response_headers'),
        ('receive_response_headers', 'awaiting_response_headers', 'response_headers_received'),
        ('receive_response_body', 'reading_response_body', 'response_body_complete'),
    ):
        _TRACE_PHASES[f'{_family}.{_operation}.started'] = _active
        _TRACE_PHASES[f'{_family}.{_operation}.complete'] = _done
        _TRACE_PHASES[f'{_family}.{_operation}.failed'] = _active

_CONCLUSIONS = {
    'connecting_tcp': ('The transport is still opening a TCP connection.',
        ['Network or proxy connectivity has not completed.']),
    'connecting_socket': ('The transport is still opening a local socket.',
        ['The configured local transport has not connected.']),
    'tls_handshake': ('The transport is still negotiating TLS.',
        ['TLS negotiation with the configured route has not completed.']),
    'uploading_request_headers': ('The transport has not finished sending request headers.',
        ['The connection or proxy may be applying upload backpressure.']),
    'uploading_request_body': ('The transport has not finished uploading the request body.',
        ['The connection or proxy may be applying upload backpressure.']),
    'awaiting_response_headers': ('The request was sent; response headers have not arrived.',
        ['The upstream service may be queued or processing.',
         'A proxy or network path may be delaying the response.']),
    'awaiting_first_response_byte': ('Response headers arrived; the first body byte has not arrived.',
        ['The upstream service may not have started its stream.',
         'A proxy may be buffering the response.']),
    'reading_response_body': ('The response body has stopped delivering bytes.',
        ['The upstream stream may be paused.',
         'A proxy or network path may be delaying subsequent bytes.']),
    'processing_received_chunk': ('Response bytes arrived; local persistence or parsing is still processing them.',
        ['Local stream archiving, disk I/O, or parsing may be slow.']),
}

class StreamWatchdog:

    def __init__(self, folder, attempt_id, idle_timeout, *,
                 threshold=DIAGNOSTIC_AFTER_SECONDS):
        if not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or threshold <= 0:
            raise ValueError('Stream diagnostic threshold must be positive and finite')
        self.folder = Path(folder)
        self.attempt_id = str(attempt_id)
        self.idle_timeout = idle_timeout
        self.threshold = float(threshold)
        self._condition = threading.Condition(threading.RLock())
        self._started = time.monotonic()
        self._started_at = time.time()
        self._last_activity = self._started
        self._next_check = self._started + self.threshold
        self._first_byte_at = self._last_byte_at = None
        self._bytes = self._chunks = self._events = self._count = 0
        self._phase = 'connect_upload_or_response_headers'
        self._trace_event = None
        self._trace_at = None
        self._headers_received = False
        self._streaming_negotiated = None
        self._status = 'monitoring'
        self._last_checked = None
        self._write_error = None
        self._stopped = False
        self._finished = False
        self._thread = None
        self._send_evidence = None
        self._response_buffer = active_response_buffer()

    def transmission(self, evidence):
        keys=('protocol','classification','wire_sha256','application_request_prepared',
            'trace_coverage_complete','application_post_started','application_response_observed',
            'connection_failure_event','proxy_connect_observed','trace_events')
        with self._condition:
            self._send_evidence={key:evidence[key] for key in keys if key in evidence}

    def start(self):
        with self._condition:
            if self._thread is not None:
                raise RuntimeError('Stream watchdog is already started')
            self._publish_latest()
            self._thread = threading.Thread(target=self._run,
                name='stream-watchdog-' + self.attempt_id[:12], daemon=True)
            self._thread.start()
        return self

    def trace(self, event, info):
        phase = _TRACE_PHASES.get(event)
        if phase is None:
            return
        with self._condition:
            if self._stopped:
                return
            self._phase = phase
            self._trace_event = event
            self._trace_at = time.time()

    def response_headers(self, *, streaming):
        with self._condition:
            self._headers_received = True
            self._streaming_negotiated = bool(streaming)
            self._phase = 'awaiting_first_response_byte'

    def activity(self, byte_count, *, sse_events=0):
        if byte_count <= 0:
            return
        with self._condition:
            if self._stopped:
                return
            now = time.time()
            self._last_activity = time.monotonic()
            self._next_check = self._last_activity + self.threshold
            self._first_byte_at = self._first_byte_at or now
            self._last_byte_at = now
            self._bytes += byte_count
            self._chunks += 1
            self._events = sse_events
            self._phase = 'processing_received_chunk'
            if self._status == 'waiting':
                self._status = 'recovered'
                self._publish_latest()
            self._condition.notify_all()

    def waiting_for_bytes(self):
        with self._condition:
            self._phase = 'reading_response_body'

    def processing_received_chunk(self):
        with self._condition:
            self._phase = 'processing_received_chunk'

    def parsed(self, sse_events):
        with self._condition:
            self._events = sse_events

    def stop(self, *, complete=False):
        with self._condition:
            if self._finished:
                return
            self._stopped = True
            self._condition.notify_all()
        if self._thread is not None:
            self._thread.join()
        with self._condition:
            self._status = 'complete' if complete else 'failed'
            self._finished = True
            self._publish_latest()

    def _snapshot(self):
        now = time.monotonic()
        phase = self._phase
        if self._headers_received and self._bytes == 0 and phase == 'reading_response_body':
            phase = 'awaiting_first_response_byte'
        conclusion, possible = _CONCLUSIONS.get(phase, (
            'No response bytes arrived during the diagnostic interval.',
            ['Connection, upload, or upstream response progress is not yet confirmed.']))
        if self._status == 'monitoring':
            conclusion = 'The stream has not reached its no-byte diagnostic threshold.'
            possible = []
        elif self._status == 'recovered':
            conclusion = 'Response bytes resumed after the diagnostic.'
            possible = []
        elif self._status == 'complete':
            conclusion = 'The response completed; no stream is currently waiting.'
            possible = []
        elif self._status == 'failed':
            conclusion = 'The request ended without a complete response; the last observed phase was ' + phase + '.'
        return dict(protocol=PROTOCOL, attempt_id=self.attempt_id, pid=os.getpid(),
            checked_at=self._last_checked, updated_at=time.time(), started_at=self._started_at,
            elapsed_seconds=round(now - self._started, 3),
            idle_seconds=round(now - self._last_activity, 3), threshold_seconds=self.threshold,
            idle_timeout_seconds=self.idle_timeout, total_response_deadline_seconds=None,
            phase=phase, waiting_phase=phase, headers_received=self._headers_received,
            streaming_negotiated=self._streaming_negotiated,
            bytes_received=self._bytes, chunks_received=self._chunks, sse_events=self._events,
            first_byte_at=self._first_byte_at, last_byte_at=self._last_byte_at,
            last_trace_event=self._trace_event, last_trace_at=self._trace_at,
            diagnostic_count=self._count, status=self._status,
            conclusion=conclusion, possible_causes=possible,
            cause_confirmed=False, request_cancelled=False, request_retried=False,
            diagnostic_error_type=self._write_error,send_evidence=self._send_evidence)

    def _write(self, path, value, *, immutable=False):
        try:
            if self._response_buffer is not None:
                self._response_buffer.stage(path,(encoded(value)+'\n').encode(),replace=not immutable)
                return
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            os.chmod(path.parent, 0o700)
            (immutable_json if immutable else write_json)(path, value)
            os.chmod(path, 0o600)
        except Exception as exc:
            self._write_error = type(exc).__name__

    def _publish_latest(self):
        self._write(self.folder / 'stream_diagnostic.json', self._snapshot())

    def _run(self):
        with self._condition:
            while not self._stopped:
                remaining = self._next_check - time.monotonic()
                if remaining > 0:
                    self._condition.wait(remaining)
                    continue
                self._status = 'waiting'
                self._count += 1
                self._last_checked = time.time()
                self._next_check = time.monotonic() + self.threshold
                self._write(self.folder / 'stream_diagnostics' / f'{self._count:06d}.json',
                    self._snapshot(), immutable=True)
                self._publish_latest()
