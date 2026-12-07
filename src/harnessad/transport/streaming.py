from base64 import b64encode
from copy import deepcopy
import http.client
import io
import json
import os
from pathlib import Path
import tempfile
import time
import traceback
import urllib.error
import urllib.request
import uuid

from harnessad.transport.api_archive import ApiArchiveError, _hash, _safe
from harnessad.core.managed_runtime import managed
from harnessad.transport.api import BudgetExceeded
from harnessad.core.common import FrozenCodeChanged, digest, encoded, write_json
from harnessad.transport.model_compat.openai_gpt_6_luna import MODEL_IDS as LUNA_MODEL_IDS
from harnessad.transport.openai_sdk import (KnownRequestNotSentError, STREAM_TIMEOUT_KEYS,
    stream_timeouts, verified_not_sent)
from harnessad.transport.stream_watchdog import DIAGNOSTIC_AFTER_SECONDS, StreamWatchdog
from harnessad.transport.response_policy import response_policy_identity
from harnessad.core.task_response_buffer import buffering, payload_sha, stage_bytes

PROTOCOL='responses_sse_idle_timeout_v1'
CORRELATION_PROTOCOL='provider_response_correlation_v1'
POLICY=dict(protocol=PROTOCOL,stream=True,include_usage=True,idle_timeout_seconds=900,
            total_response_deadline_seconds=None,activity='any_received_bytes_including_heartbeat',
            preserve_messages_and_tools=True,retain_underlying_error_chain=True)

class StreamIncompleteError(ConnectionError):pass
class StreamOutputLimitError(StreamIncompleteError):
    def __init__(self,guard):
        super().__init__('Unfinished tool arguments exceeded the request output limit; the sent request must not be replayed')
        self.guard=guard
class RemoteStreamError(RuntimeError):pass
class StreamingTransportFailure(RuntimeError):
    def __init__(self,message,details):super().__init__(message);self.details=details

def idle_timeout(client):
    overrides=getattr(client,'__dict__',{})
    if 'stream_idle_timeout' in overrides:return overrides['stream_idle_timeout']
    return client.config['timeout'] if 'timeout' in client.config else POLICY['idle_timeout_seconds']

def wire_body(config,messages,tools,tool_choice=None):
    from harnessad.transport.readonly import request_body
    logical=request_body(config,messages,tools,tool_choice)
    body=deepcopy(logical);body['stream']=True
    if {k:v for k,v in body.items() if k not in ('stream','stream_options')}!={k:v for k,v in logical.items() if k not in ('stream','stream_options')}:
        raise FrozenCodeChanged('Streaming transport changed a non-transport parameter')
    return body

def error_details(error,secrets=()):
    seen=set()
    def describe(exc):
        if id(exc) in seen:return dict(type=type(exc).__name__,cycle=True)
        seen.add(id(exc));result=dict(type=type(exc).__name__,module=type(exc).__module__,message=str(exc),repr=repr(exc),args=[repr(a) for a in getattr(exc,'args',())])
        for name in ('errno','strerror','filename','code'):
            value=getattr(exc,name,None)
            if isinstance(value,(str,int,float,bool)):result[name]=value
        reason=getattr(exc,'reason',None)
        if reason is not None:result['reason']=describe(reason) if isinstance(reason,BaseException) else repr(reason)
        if exc.__cause__ is not None:result['cause']=describe(exc.__cause__)
        if exc.__context__ is not None and exc.__context__ is not exc.__cause__:result['context']=describe(exc.__context__)
        return result
    return _safe(dict(exception=describe(error),traceback=''.join(traceback.format_exception(type(error),error,error.__traceback__))),secrets)

def _same_finished_item(streamed, terminal, model):
    if model in LUNA_MODEL_IDS and streamed.get('type') == 'reasoning':
        previous = streamed.get('encrypted_content')
        final = terminal.get('encrypted_content')
        if isinstance(previous, str) and previous and isinstance(final, str) and final:
            streamed = dict(streamed, encrypted_content=final)
    return streamed == terminal

class Accumulator:
    def __init__(self,output_policy=None):
        self.output_policy=deepcopy(output_policy);self.done=False;self.events=0
        self.items={};self.arguments_done=set();self.finished_items=set();self.native_response=None
        self.identity=None;self.sequence=None

    def pending_limit_violation(self):
        if self.output_policy is None:return None
        limit=self.output_policy['tool_arguments_utf8_bytes']
        for index,item in sorted(self.items.items()):
            if item.get('type')!='function_call' or index in self.arguments_done or index in self.finished_items:continue
            observed=len(item.get('arguments','').encode('utf-8'))
            if observed>limit:
                return dict(reason='unfinished_tool_arguments_limit',limit_bytes=limit,
                    observed_bytes=observed,output_index=index,call_id=item.get('call_id'),
                    policy_identity=digest(self.output_policy))
        return None

    def _identity(self,response):
        if not isinstance(response,dict) or not isinstance(response.get('id'),str):
            raise StreamIncompleteError('Responses stream has no native response identity')
        if not managed() and self.identity is not None and self.identity != response['id']:
            raise StreamIncompleteError('Responses stream identity changed')
        self.identity=response['id']

    def _index(self,event):
        index=event.get('output_index')
        if type(index) is not int or index<0:raise StreamIncompleteError('Responses output index is invalid')
        return index

    def feed(self,event):
        if event.strip()=='[DONE]':
            if not self.done:raise StreamIncompleteError('Responses done marker has no terminal response event')
            return
        if self.done:raise StreamIncompleteError('Responses emitted data after a terminal response')
        value=json.loads(event);self.events+=1
        if not isinstance(value,dict):raise StreamIncompleteError('Responses event must be an object')
        kind=value.get('type')
        if kind=='error' or kind=='response.failed':raise RemoteStreamError('Responses provider emitted an error event')
        if not isinstance(kind,str) or not kind.startswith('response.'):
            raise StreamIncompleteError('Current stream requires native Responses events')
        sequence=value.get('sequence_number')
        if sequence is not None:
            if type(sequence) is not int or sequence<0 or self.sequence is not None and sequence<=self.sequence:
                raise StreamIncompleteError('Responses event sequence changed or repeated')
            self.sequence=sequence
        if kind in ('response.created','response.in_progress'):
            self._identity(value.get('response'))
        elif kind=='response.output_item.added':
            index=self._index(value);item=value.get('item')
            if index in self.items or not isinstance(item,dict):raise StreamIncompleteError('Responses output item registration changed')
            self.items[index]=deepcopy(item)
        elif kind in ('response.function_call_arguments.delta','response.function_call_arguments.done'):
            index=self._index(value);item=self.items.get(index)
            if not isinstance(item,dict) or item.get('type')!='function_call' or value.get('item_id')!=item.get('id'):
                raise StreamIncompleteError('Responses arguments belong to another output item')
            if index in self.arguments_done:raise StreamIncompleteError('Responses arguments changed after completion')
            field='delta' if kind.endswith('.delta') else 'arguments';text=value.get(field)
            if not isinstance(text,str):raise StreamIncompleteError('Responses arguments are not exact text')
            previous=item.get('arguments','')
            if kind.endswith('.delta'):item['arguments']=previous+text
            else:
                if previous and previous!=text:raise StreamIncompleteError('Responses final arguments differ from streamed deltas')
                item['arguments']=text;self.arguments_done.add(index)
        elif kind=='response.output_item.done':
            index=self._index(value);item=value.get('item');previous=self.items.get(index)
            if not isinstance(item,dict):raise StreamIncompleteError('Responses completed item is missing')
            if previous is not None:
                if previous.get('id')!=item.get('id') or previous.get('type')!=item.get('type'):
                    raise StreamIncompleteError('Responses completed item identity changed')
                if item.get('type')=='function_call' and previous.get('arguments') and previous['arguments']!=item.get('arguments'):
                    raise StreamIncompleteError('Responses completed arguments differ from streamed deltas')
            self.items[index]=deepcopy(item);self.finished_items.add(index)
        elif kind in ('response.completed','response.incomplete'):
            response=value.get('response');self._identity(response)
            expected='completed' if kind=='response.completed' else 'incomplete'
            if response.get('status')!=expected:raise StreamIncompleteError('Responses terminal event and status disagree')
            output=response.get('output')
            if not isinstance(output,list):raise StreamIncompleteError('Responses terminal output is missing')
            for index,item in self.items.items():
                if index>=len(output) or item.get('id')!=output[index].get('id') or item.get('type')!=output[index].get('type'):
                    raise StreamIncompleteError('Responses terminal output identity differs from streamed items')
                if index in self.finished_items and not _same_finished_item(item,output[index],response.get('model')):
                    raise StreamIncompleteError('Responses terminal output differs from completed streamed items')
                if item.get('type')=='function_call':
                    final=output[index]
                    if (any(item.get(key)!=final.get(key) for key in ('call_id','name')) or
                            not final.get('arguments','').startswith(item.get('arguments','')) or
                            index in self.arguments_done and item.get('arguments')!=final.get('arguments')):
                        raise StreamIncompleteError('Responses terminal function differs from its streamed arguments')
            from harnessad.transport.responses import normalize_response
            normalize_response(response)
            self.native_response=deepcopy(response);self.done=True

    def finish(self):
        if not self.done or self.native_response is None:
            raise StreamIncompleteError('Stream ended without a native Responses terminal event; partial bytes remain unknown')
        from harnessad.transport.responses import normalize_response
        return normalize_response(self.native_response)

def _safe_correlation_id(identifier, secrets):
    return (isinstance(identifier,str) and 0<len(identifier)<=512 and identifier.isascii() and
        identifier.isprintable() and not any(char.isspace() or char==',' for char in identifier) and
        not any(secret and secret in identifier for secret in secrets))

def _persist_raw_stream(path, raw):
    if buffering():
        record = dict(protocol='harnessad_stream_bytes_v1', encoding='base64',
                      sha256=_hash(raw), bytes=len(raw), data=b64encode(raw).decode('ascii'))
        stage_bytes(path.with_name('stream.json'), (encoded(record) + '\n').encode())
        return
    try:
        fd, temporary = tempfile.mkstemp(dir=path.parent, prefix='.stream-')
        try:
            with os.fdopen(fd, 'wb') as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            os.link(temporary, path)
        finally:
            os.unlink(temporary)
    except OSError as error:
        raise ApiArchiveError('Cannot persist raw model stream: ' + type(error).__name__) from error

def open_stream(audit,opener,request,idle_timeout,*,diagnostic_after=DIAGNOSTIC_AFTER_SECONDS):
    output_policy=response_policy_identity()
    limits = stream_timeouts(getattr(request, '_harness_stream_timeouts', None), timeout=idle_timeout)
    first_byte = limits['stream_first_byte_timeout_seconds']
    read_idle = limits['stream_idle_timeout_seconds']
    started=time.monotonic();raw=bytearray();stats=dict(protocol=PROTOCOL,idle_timeout_seconds=read_idle,
        first_byte_timeout_seconds=first_byte,
        total_response_deadline_seconds=None,phase='connect_upload_or_response_headers',bytes_received=0,
        chunks_received=0,sse_events=0,sse_comments_received=0,sse_data_frames_received=0,
        first_byte_at=None,last_byte_at=None,complete=False)
    if output_policy is not None:stats['response_policy']=output_policy
    progress=audit.folder/'stream_progress.json';raw_path=audit.folder/'stream.raw';parser=Accumulator(output_policy);last_flush=0
    def update(force=False):
        nonlocal last_flush
        now=time.monotonic()
        if force or now-last_flush>=1:
            report = dict(stats,elapsed_seconds=round(now-started,3),updated_at=time.time())
            if not stage_bytes(progress,(encoded(report)+'\n').encode(),replace=True):
                write_json(progress,report)
                os.chmod(progress,0o600)
            last_flush=now

    def record_response_correlation(headers, status):
        identifiers = [value for name, value in headers.items() if name.lower() == 'x-request-id']
        if not identifiers:
            stats['response_correlation_status']='header_absent'
            return
        if len(identifiers)!=1 or not _safe_correlation_id(identifiers[0],audit.secrets):
            stats['response_correlation_status']='header_invalid'
            return
        try:
            audit.archive._write(audit.folder/'response_correlation.json', dict(
                protocol=CORRELATION_PROTOCOL, attempt_id=audit.metadata['attempt_id'],
                request_id=audit.metadata['request_id'], wire_sha256=_hash(request.data),
                http_status=status, response_x_request_id=identifiers[0]),buffered=True)
            stats['response_correlation_status']='archived'
        except ApiArchiveError:
            stats['response_correlation_status']='archive_write_failed'

    watchdog=StreamWatchdog(audit.folder,audit.metadata['attempt_id'],read_idle,threshold=diagnostic_after)
    request._harness_stream_watchdog=watchdog
    try:
        transport_policy=dict(POLICY,idle_timeout_seconds=idle_timeout,
            first_byte_timeout_seconds=first_byte,stream_read_timeout_seconds=read_idle)
        if output_policy is not None:transport_policy['response_policy']=output_policy
        audit.archive._write(audit.folder/'dispatch.json',dict(attempt_id=audit.metadata['attempt_id'],at=time.time(),transport_policy=transport_policy))
        audit.dispatched=True;audit.metadata['network_dispatch_started']=True;update(True);watchdog.start()
        try:
            with opener.open(request,timeout=idle_timeout) as response:
                status=getattr(response,'status',200);headers={k:v for k,v in response.headers.items() if k.lower() in ('content-type','x-request-id','retry-after','date')}
                is_sse='text/event-stream' in response.headers.get('Content-Type','').lower()
                watchdog.response_headers(streaming=is_sse)
                stats.update(phase='read_stream' if is_sse else 'read_nonstream_response',http_status=status,content_type=response.headers.get('Content-Type'),streaming_negotiated=is_sse)
                record_response_correlation(response.headers, status)
                line_buffer=b'';data_lines=[];done_marker=False
                def dispatch():
                    nonlocal data_lines, done_marker
                    if data_lines:
                        stats['sse_data_frames_received']+=1
                        previous_identity=parser.identity
                        event = '\n'.join(data_lines)
                        parser.feed(event)
                        done_marker = event.strip() == '[DONE]'
                        data_lines=[]
                        stats['sse_events']=parser.events
                        if parser.identity!=previous_identity and _safe_correlation_id(parser.identity,audit.secrets):
                            stats['response_native_id']=parser.identity
                        watchdog.parsed(parser.events)
                        guard=parser.pending_limit_violation()
                        if guard is not None:raise StreamOutputLimitError(guard)
                while True:
                    watchdog.waiting_for_bytes()
                    chunk=response.read1(65536)
                    if not chunk:break
                    now=time.time();stats['first_byte_at']=stats['first_byte_at'] or now;stats['last_byte_at']=now
                    stats['bytes_received']+=len(chunk);stats['chunks_received']+=1
                    watchdog.activity(len(chunk),sse_events=parser.events)
                    raw.extend(chunk)
                    if is_sse:
                        line_buffer+=chunk
                        while b'\n' in line_buffer:
                            line,line_buffer=line_buffer.split(b'\n',1);line=line.rstrip(b'\r').decode('utf-8')
                            if not line:dispatch()
                            elif line.startswith('data:'):data_lines.append(line[5:].lstrip(' '))
                            elif line.startswith(':'):stats['sse_comments_received']+=1
                            if done_marker:break
                    update()
                    if done_marker:break
                watchdog.processing_received_chunk()
                if is_sse:
                    if line_buffer:
                        line=line_buffer.rstrip(b'\r').decode('utf-8')
                        if line.startswith('data:'):data_lines.append(line[5:].lstrip(' '))
                        elif line.startswith(':'):stats['sse_comments_received']+=1
                    dispatch();value=parser.finish();stats['completed_by']='native_response_'+parser.native_response['status']
                else:
                    native=json.loads(raw);stats['completed_by']='native_nonstream_json_eof'
                    if isinstance(native,dict) and native.get('error'):raise RemoteStreamError('Responses provider returned an error')
                    from harnessad.transport.responses import normalize_response
                    value=normalize_response(native)
                if not isinstance(value,dict) or not value.get('choices'):raise StreamIncompleteError('Response has no choices')
                watchdog.stop(complete=True)
        finally:
            _persist_raw_stream(raw_path, raw)
        audit._response(bytes(raw),status,headers,value)
        stats.update(phase='complete',complete=True);update(True)
        audit.finish('http_success',http_status=status,model=value.get('model'),usage=value.get('usage'),stream=stats)
        return value
    except ApiArchiveError:raise
    except BaseException as exc:
        if isinstance(exc,StreamOutputLimitError):stats['stream_output_guard']=exc.guard
        if isinstance(exc,urllib.error.HTTPError):
            stats['http_status']=exc.code
            record_response_correlation(exc.headers or {}, exc.code)
        details=error_details(exc,audit.secrets);stats.update(error_type=type(exc).__name__,error=details);update(True)
        audit.archive._write(audit.folder/'error_details.json',dict(details,stream=stats),buffered=True)
        if isinstance(exc,KnownRequestNotSentError) and verified_not_sent(exc.send_evidence):
            evidence_path=audit.folder/'send_evidence.json'
            audit.archive._write(evidence_path,dict(send_evidence=exc.send_evidence),buffered=True)
            audit.finish('known_not_sent',error_type=type(exc).__name__,error_details=details,
                stream=stats,server_received=False,application_request_sent=False,
                send_evidence=exc.send_evidence)
            archive_paths = (audit.folder/'request.json', evidence_path, audit.folder/'outcome.json')
            if managed():
                exc.archive_proofs = {path.stem: str(path) for path in archive_paths}
            else:
                exc.archive_proofs = {str(path): payload_sha(path) for path in archive_paths}
        elif isinstance(exc,urllib.error.HTTPError):
            error_raw=exc.read();exc.fp=io.BytesIO(error_raw)
            audit._response(error_raw,exc.code,dict(exc.headers or {}),None)
            audit.finish('http_error',http_status=exc.code,error_type=type(exc).__name__,error_details=details,stream=stats)
        elif isinstance(exc,(urllib.error.URLError,TimeoutError,ConnectionError,http.client.HTTPException,RemoteStreamError,ValueError)):
            audit.finish('transport_error' if not isinstance(exc,RemoteStreamError) else 'remote_stream_error',
                         error_type=type(exc).__name__,error_details=details,stream=stats,server_received='unknown',
                         **(dict(stream_output_guard=exc.guard) if isinstance(exc,StreamOutputLimitError) else {}))
        else:audit.not_sent(exc)
        raise
    finally:
        watchdog.stop(complete=stats['complete'])
        if getattr(request,'_harness_stream_watchdog',None) is watchdog:
            del request._harness_stream_watchdog

def complete(self,messages,tools,request_id,*,tool_choice=None):
    from harnessad.core.policy import validate_tool_contracts
    from harnessad.core.prompt_language import messages_english
    validate_tool_contracts(tools);messages_english(messages)
    from harnessad.transport.preflight import connection_settings
    cfg=self.config;key,base=connection_settings(cfg)
    priced=cfg.get('input_cny_per_million') is not None and cfg.get('output_cny_per_million') is not None
    if not priced and not self.unpriced_smoke_calls and not self.unpriced_campaign:raise ValueError('Configure prices or explicit unpriced authorization')
    self.budget.admit();body=wire_body(cfg,messages,tools,tool_choice)
    from harnessad.transport.responses import ENDPOINT_SUFFIX
    request=urllib.request.Request(base.rstrip('/')+ENDPOINT_SUFFIX,data=encoded(body).encode(),
        headers={'Content-Type':'application/json','Accept':'text/event-stream','Authorization':'Bearer '+key,'X-Request-ID':request_id})
    request._harness_stream_timeouts = {name: cfg[name] for name in STREAM_TIMEOUT_KEYS if name in cfg}
    from harnessad.transport.openai_sdk import build_opener
    opener=build_opener()
    if self.gate is None:raise RuntimeError('HTTP gate not installed')
    idle=idle_timeout(self);last=None
    from harnessad.transport.durable import ManagedRequestTimeout, managed_dispatch_attempt
    from harnessad.transport.unknown_retry import single_post_active
    single_post=single_post_active()
    attempt = managed_dispatch_attempt()
    failures = 0
    while True:
        billing_id=request_id+':'+str(attempt)+':'+uuid.uuid4().hex
        audit=self.archive.prepare(request,request_id,attempt,billing_id,secrets=(key,))
        try:
            with self.gate.attempt(request_id,attempt):
                if priced:
                    from harnessad.transport.readonly import output_reservation_tokens
                    from harnessad.transport.api import reservation_input_price
                    self.budget.reserve(billing_id,(len(request.data)*reservation_input_price(cfg)+output_reservation_tokens(cfg)*cfg['output_cny_per_million'])/1e6)
                elif self.unpriced_campaign:self.budget.reserve_authorized_unpriced(billing_id)
                else:self.budget.reserve_unpriced_smoke(billing_id,self.unpriced_smoke_calls)
                try:
                    value=open_stream(audit,opener,request,idle,
                        diagnostic_after=getattr(self,'stream_diagnostic_after',DIAGNOSTIC_AFTER_SECONDS))
                except TimeoutError as exc:
                    if managed():
                        raise ManagedRequestTimeout(attempt_id=audit.metadata['attempt_id'],
                                                    billing_id=billing_id) from exc
                    raise
            self.budget.record(billing_id,value,cfg);return value
        except (FrozenCodeChanged,ApiArchiveError,BudgetExceeded) as exc:
            if not audit.finished:audit.not_sent(exc)
            raise
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and getattr(self.gate,'retry_rate_limits',False) and not single_post:
                attempt += 1
                continue
            last=exc
            if single_post or exc.code not in (429,500,502,503,504) or failures>=cfg['retries']:
                from harnessad.transport.api import http_error_details
                details=error_details(exc,(key,base))
                details['provider']=http_error_details(exc,audit,(key,base))
                raise StreamingTransportFailure('API HTTP '+str(exc.code)+'; full response and error chain are archived at '+str(audit.folder),details) from exc
        except KnownRequestNotSentError as exc:
            self.budget.record_not_sent(billing_id,exc.send_evidence,exc.archive_proofs)
            if managed() and exc.timed_out:
                raise ManagedRequestTimeout(attempt_id=audit.metadata['attempt_id'],
                                            billing_id=billing_id, not_sent=True) from exc
            last=exc
            if single_post or failures>=cfg['retries']:raise
        except RemoteStreamError as exc:
            if buffering() or getattr(self,'fail_on_unknown_outcome',False):
                from harnessad.transport.durable import UnknownRequestOutcome
                raise UnknownRequestOutcome('Remote stream did not finish; retry is blocked') from exc
            raise
        except StreamOutputLimitError as exc:
            from harnessad.transport.durable import UnknownRequestOutcome
            raise UnknownRequestOutcome('Evolution output limit stopped an unfinished sent response; retry is blocked') from exc
        except (urllib.error.URLError,TimeoutError,ConnectionError,http.client.HTTPException,ValueError) as exc:
            if buffering() or getattr(self,'fail_on_unknown_outcome',False):
                from harnessad.transport.durable import UnknownRequestOutcome
                raise UnknownRequestOutcome('Streaming response outcome is unknown; retry is blocked') from exc
            last=exc
            if failures>=cfg['retries']:
                details=error_details(exc,(key,base))
                message=_safe('API streaming transport failed after retries: '+type(exc).__name__+': '+str(exc),(key,base))
                raise StreamingTransportFailure(message,details) from exc
        except BaseException as exc:audit.not_sent(exc);raise
        failures += 1
        attempt += 1
        time.sleep(min(2**(failures-1),8))
    raise AssertionError('Unreachable streaming retry state')

def install():
    from harnessad.transport import readonly
    from harnessad.execution.pipeline_transport import PipelinedFlashClient
    original = readonly.call_identity
    if not getattr(original, 'streaming_identity', False):
        def identity(client, messages, tools, request_id, tool_choice=None, protocol=readonly.PROTOCOL):
            if not getattr(client, 'streaming_transport', False):
                return original(client, messages, tools, request_id, tool_choice, protocol)
            binding=dict(request=wire_body(client.config, messages, tools, tool_choice),
                endpoint=readonly.endpoint_identity(client.config), protocol=protocol,
                logical_task=request_id, transport_policy=dict(POLICY,
                    idle_timeout_seconds=idle_timeout(client)))
            if response_policy_identity() is not None:binding['response_policy']=response_policy_identity()
            return digest(binding)
        identity.streaming_identity = True
        readonly.call_identity = identity
    PipelinedFlashClient.streaming_transport = True
    PipelinedFlashClient._complete_transport = complete
