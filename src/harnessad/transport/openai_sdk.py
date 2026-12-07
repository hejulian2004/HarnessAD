from copy import deepcopy
import hashlib
import io
import json
import math
import time
import urllib.error

import httpx2 as httpx
from openai import (APIConnectionError,APIError,APIStatusError,APITimeoutError,
    DefaultHttpxClient,OpenAI)

from harnessad.core.common import FrozenCodeChanged
from harnessad.core.config import api_proxy_enabled

PROTOCOL='openai_sdk_archived_wire_v1'
SEND_EVIDENCE_PROTOCOL='sdk_application_send_evidence_v1'
STREAM_TIMEOUT_KEYS = ('stream_first_byte_timeout_seconds', 'stream_idle_timeout_seconds')
_CONNECTION_OPERATIONS={family+'.'+operation for family in ('connection','proxy','http_proxy')
    for operation in ('connect_tcp','connect_unix_socket','start_tls')}
_HTTP_OPERATIONS={family+'.'+operation for family in ('http11','http2') for operation in
    ('send_request_headers','send_request_body','receive_response_headers','receive_response_body')}

def stream_timeouts(overrides=None, *, timeout=None):
    from harnessad.transport.archive_queue import settings

    defaults = settings()
    overrides = overrides or {}
    values = {}
    for key in STREAM_TIMEOUT_KEYS:
        value = overrides.get(key, defaults[key])
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'{key} must be a finite positive number')
        values[key] = value if timeout is None else min(value, timeout)
    return values

def verified_not_sent(evidence,wire_sha256=None):
    return (isinstance(evidence,dict) and evidence.get('protocol')==SEND_EVIDENCE_PROTOCOL
        and evidence.get('classification')=='known_not_sent'
        and evidence.get('application_request_prepared') is True
        and evidence.get('trace_coverage_complete') is True
        and evidence.get('application_post_started') is False
        and evidence.get('application_response_observed') is False
        and evidence.get('connection_failure_event') in {name+'.failed' for name in _CONNECTION_OPERATIONS}
        and isinstance(evidence.get('wire_sha256'),str) and len(evidence['wire_sha256'])==64
        and (wire_sha256 is None or evidence['wire_sha256']==wire_sha256))

class KnownRequestNotSentError(ConnectionError):
    def __init__(self,evidence,*,timed_out=False):
        if not verified_not_sent(evidence):raise ValueError('Incomplete pre-send evidence')
        super().__init__('Connection failed before any model POST was sent')
        self.send_evidence=deepcopy(evidence)
        self.archive_proofs={}
        self.timed_out=timed_out

class RequestSendEvidence:
    def __init__(self,wire):
        self.wire_sha256=hashlib.sha256(wire).hexdigest()
        self.prepared=False;self.coverage=True;self.post_started=False
        self.response_observed=False;self.proxy_connect=False;self.failure=None
        self.pending={};self.connection_pending=set();self.trace_events=0

    def application_prepared(self):self.prepared=True

    @staticmethod
    def _method(info):
        try:
            request=info.get('request') if isinstance(info,dict) else None
            method=getattr(request,'method',None)
            if method in (b'POST','POST'):return 'POST'
            if method in (b'CONNECT','CONNECT'):return 'CONNECT'
        except Exception:pass
        return None

    def trace(self,event,info):
        self.trace_events+=1
        try:
            operation,stage=event.rsplit('.',1)
            if operation in _CONNECTION_OPERATIONS and stage in ('started','complete','failed'):
                if stage=='started':self.connection_pending.add(operation)
                else:
                    if operation not in self.connection_pending:self.coverage=False
                    self.connection_pending.discard(operation)
                self.failure=event if stage=='failed' else None
                return
            if operation in _HTTP_OPERATIONS and stage in ('started','complete','failed'):
                if stage=='started':
                    method=self._method(info);self.pending[operation]=method
                else:method=self.pending.pop(operation,None)
                if method not in ('POST','CONNECT'):
                    self.coverage=False;return
                if method=='CONNECT':self.proxy_connect=True;return
                if '.send_request_' in operation:self.post_started=True
                else:self.response_observed=True
                return
            if operation in {family+'.response_closed' for family in ('http11','http2')}:
                return
            self.coverage=False
        except Exception:
            self.coverage=False

    def snapshot(self):
        known=(self.prepared and self.coverage and not self.post_started and
            not self.response_observed and self.failure is not None)
        return dict(protocol=SEND_EVIDENCE_PROTOCOL,
            classification='known_not_sent' if known else 'unknown',
            wire_sha256=self.wire_sha256,application_request_prepared=self.prepared,
            trace_coverage_complete=self.coverage,application_post_started=self.post_started,
            application_response_observed=self.response_observed,
            connection_failure_event=self.failure,proxy_connect_observed=self.proxy_connect,
            trace_events=self.trace_events)

def _raise_transport(error,url,send_evidence=None):
    timed_out = isinstance(error, (APITimeoutError, httpx.TimeoutException))
    if isinstance(error,(APIConnectionError,APITimeoutError,httpx.RequestError)) and verified_not_sent(send_evidence):
        raise KnownRequestNotSentError(send_evidence, timed_out=timed_out) from error
    if isinstance(error,APIStatusError):
        response=error.response
        try:raw=response.content
        except httpx.ResponseNotRead:raw=response.read()
        mapped=urllib.error.HTTPError(url,response.status_code,response.reason_phrase,
            response.headers,io.BytesIO(raw))
        raise mapped from error
    if timed_out:
        raise TimeoutError(str(error)) from error
    if isinstance(error,(APIConnectionError,APIError,httpx.HTTPError)):
        raise urllib.error.URLError(error) from error
    raise error

class _ExactWireClient(DefaultHttpxClient):
    def __init__(self,wire,body,**kwargs):
        super().__init__(**kwargs)
        self._sealed_wire=wire;self._sealed_body=body

    def build_request(self,method,url,**kwargs):
        try:
            body=kwargs['json'] if 'json' in kwargs else json.loads(kwargs.get('content',b''))
        except (TypeError,ValueError) as exc:
            raise FrozenCodeChanged('OpenAI SDK produced an unregistered Responses wire format') from exc
        if method.upper()!='POST' or body!=self._sealed_body:
            raise FrozenCodeChanged('OpenAI SDK changed the sealed Responses request')
        kwargs.pop('json',None)
        kwargs['content']=self._sealed_wire
        trace=getattr(self,'_harness_stream_trace',None)
        if trace is not None:
            kwargs['extensions']={**(kwargs.get('extensions') or {}),'trace':trace}
        request=super().build_request(method,url,**kwargs)
        evidence=getattr(self,'_harness_send_evidence',None)
        if evidence is not None:evidence.application_prepared()
        return request

class SDKResponse:
    def __init__(self,request,timeout):
        self.request=request;self.timeout=timeout;self._client=None;self._context=None
        self._raw=None;self._chunks=None;self._buffer=b'';self.closed=False
        self._send_evidence=RequestSendEvidence(request.data or b'')
        self._first_chunk=False;self._response_wait_started=None

    def _trace(self,event,info):
        if event in ('http11.send_request_body.complete','http2.send_request_body.complete'):
            self._response_wait_started=time.monotonic()
        self._send_evidence.trace(event,info)
        watchdog=getattr(self.request,'_harness_stream_watchdog',None)
        if watchdog is not None:
            watchdog.trace(event,info)
            watchdog.transmission(self._send_evidence.snapshot())

    def __enter__(self):
        try:
            from harnessad.transport.responses import ENDPOINT_SUFFIX
            suffix=ENDPOINT_SUFFIX;url=self.request.full_url
            if self.request.get_method()!='POST' or not url.endswith(suffix):
                raise ValueError('OpenAI SDK opener accepts only Responses POST requests')
            body=json.loads(self.request.data)
            if (not isinstance(body,dict) or 'model' not in body or 'input' not in body or
                    any(key in body for key in ('messages','max_tokens','max_completion_tokens','thinking','reasoning_effort'))):
                raise ValueError('OpenAI SDK opener requires the sealed native Responses model and input')
            headers={key.lower():value for key,value in self.request.header_items()}
            authorization=headers.pop('authorization','')
            if not authorization.startswith('Bearer ') or not authorization[7:]:
                raise ValueError('OpenAI SDK opener requires the configured bearer credential')
            base=url[:-len(suffix)]
            timeout=httpx.Timeout(self.timeout)
            watchdog=getattr(self.request,'_harness_stream_watchdog',None)
            if watchdog is not None:
                limits = stream_timeouts(getattr(self.request, '_harness_stream_timeouts', None),
                                         timeout=self.timeout)
                first = limits['stream_first_byte_timeout_seconds']
                timeout=httpx.Timeout(self.timeout,connect=first,read=first)
                self._response_wait_started=time.monotonic()
            http_client=_ExactWireClient(self.request.data,body,
                trust_env=api_proxy_enabled(),timeout=timeout,follow_redirects=False)
            http_client._harness_stream_trace=self._trace
            http_client._harness_send_evidence=self._send_evidence
            try:
                self._client=OpenAI(api_key=authorization[7:],base_url=base,
                    max_retries=0,timeout=timeout,http_client=http_client)
            except BaseException:
                http_client.close();raise
            extra=deepcopy(body);model=extra.pop('model');inputs=extra.pop('input')
            headers.setdefault('accept-encoding','identity')
            self._context=self._client.responses.with_streaming_response.create(
                model=model,input=inputs,extra_body=extra,extra_headers=headers,
                timeout=timeout)
            self._raw=self._context.__enter__()
            self.status=self._raw.status_code;self.headers=self._raw.headers
            if watchdog is not None:
                network=self._raw.http_response.extensions['network_stream']
                original_read=network.read
                idle=limits['stream_idle_timeout_seconds']
                def timed_read(max_bytes,timeout=None):
                    remaining=first-(time.monotonic()-self._response_wait_started)
                    limit=idle if self._first_chunk else min(first,remaining)
                    if limit<=0:raise httpx.ReadTimeout('First response data deadline exceeded')
                    return original_read(max_bytes,timeout=limit)
                network.read=timed_read
            self._chunks=iter(self._raw.iter_bytes(chunk_size=None))
            return self
        except BaseException as error:
            evidence=self._send_evidence.snapshot()
            self.close()
            enabled=getattr(self.request,'_harness_stream_watchdog',None) is not None
            _raise_transport(error,self.request.full_url,evidence if enabled else None)

    def read1(self,size=-1):
        if self.closed:raise ValueError('Read from a closed SDK response')
        if size==0:return b''
        try:
            while not self._buffer:
                try:
                    self._buffer=next(self._chunks)
                    if self._buffer:self._first_chunk=True
                except StopIteration:return b''
            if size is None or size<0:
                result,self._buffer=self._buffer,b''
            else:
                result,self._buffer=self._buffer[:size],self._buffer[size:]
            return result
        except BaseException as error:
            _raise_transport(error,self.request.full_url)

    def read(self,size=-1):
        pieces=[];remaining=size
        while remaining is None or remaining<0 or remaining>0:
            chunk=self.read1(remaining)
            if not chunk:break
            pieces.append(chunk)
            if remaining is not None and remaining>=0:remaining-=len(chunk)
        return b''.join(pieces)

    def close(self):
        if self.closed:return
        self.closed=True
        try:
            if self._raw is not None:self._raw.close()
        finally:
            if self._client is not None:self._client.close()

    def __exit__(self,exc_type,exc,tb):
        self.close()
        return False

class SDKOpener:
    def open(self,request,timeout=None):
        return SDKResponse(request,timeout)

def build_opener():
    return SDKOpener()
