from copy import deepcopy
from contextvars import ContextVar
import fcntl
import hashlib
import json
from pathlib import Path
import re
from threading import Lock
from urllib.parse import quote
from harnessad.core.json_store import StoreError
from harnessad.core.managed_runtime import PauseRequested, managed
from harnessad.core.task_response_buffer import buffering, payload_exists, payload_sha, read_bytes, stage_bytes

from harnessad.core.common import FrozenCodeChanged, digest, encoded, immutable_json, read_json, sha, write_json
from harnessad.core.managed_runtime import Paused, UnknownRequestOutcome as SubagentUnknownRequestOutcome
from harnessad.inspection.errors import DetectionDispatchBlocked
from harnessad.transport.api import APIHTTPFailure, BudgetExceeded
from harnessad.transport.api_archive import _SCOPE, _safe, inferred_agent, read_record

PROTOCOL = 'durable_model_requests_v1'
_CONTEXT_REQUEST = re.compile(r'(.+):context:([0-9a-f]{64})(?::context_read:[0-9]+)?')
_MANAGED_DISPATCH_ATTEMPT = ContextVar('managed_dispatch_attempt', default=0)

class UnknownRequestOutcome(SubagentUnknownRequestOutcome, FrozenCodeChanged):
    pass

class ManagedProviderOutcomeUnknown(UnknownRequestOutcome):

    def __init__(self, request_id, message=None):
        self.request_id = request_id
        super().__init__(message or f'Provider outcome is unknown for {request_id}')

class ResponsePayloadMissing(UnknownRequestOutcome):
    pass

class ManagedRequestTimeout(UnknownRequestOutcome):

    def __init__(self, *, attempt_id, billing_id, not_sent=False):
        super().__init__('Model request timed out')
        self.attempt_id = attempt_id
        self.billing_id = billing_id
        self.not_sent = not_sent

def managed_dispatch_attempt():
    return _MANAGED_DISPATCH_ATTEMPT.get()

def _seal(path, value, *, buffered=False):
    body = dict(value, identity=digest(value))
    try:
        if payload_exists(path):
            if _read(path) != body:
                raise FrozenCodeChanged('Durable model request receipt conflict')
        elif not (buffered and stage_bytes(path,(encoded(body)+'\n').encode())):
            immutable_json(path, body)
    except (OSError, ValueError, TypeError) as exc:
        raise FrozenCodeChanged('Durable model request receipt conflict') from exc
    return body

def _read(path):
    try:
        body = json.loads(read_bytes(path))
        if not isinstance(body, dict) or body.get('identity') != digest(
                {key:value for key,value in body.items() if key != 'identity'}):
            raise ValueError('Durable receipt hash changed')
        return body
    except (OSError, ValueError, TypeError) as exc:
        raise FrozenCodeChanged('Durable model request receipt changed') from exc

def _normalized(value):
    from harnessad.transport.responses import verify_normalized
    try:return verify_normalized(value)
    except (ValueError,TypeError,KeyError) as exc:
        raise FrozenCodeChanged('Durable Responses receipt differs from its native response') from exc

def _http_failure_details(error):
    from harnessad.transport.streaming import StreamingTransportFailure
    if not isinstance(error, (APIHTTPFailure, StreamingTransportFailure)): return None
    details = getattr(error, 'details', None)
    if not isinstance(details, dict): return None
    provider = details.get('provider', details)
    if not isinstance(provider, dict) or type(provider.get('http_status')) is not int: return None
    if not 400 <= provider['http_status'] < 600: return None
    return details

def _wire(client, messages, tools, tool_choice):
    if getattr(client, 'streaming_transport', False):
        from harnessad.transport.streaming import wire_body
        return wire_body(client.config, messages, tools, tool_choice)
    from harnessad.transport.readonly import request_body
    return request_body(client.config, messages, tools, tool_choice)

class DurableRequests:
    def __init__(self, root, run_identity, control=None, *, key_pool=None):
        if not isinstance(run_identity, str) or not run_identity.strip():
            raise ValueError('Durable model requests require a run identity')
        self.root = Path(root).resolve()
        self.run_identity = run_identity
        self.key_pool = key_pool
        self.control = None
        self.set_control(control)
        self.root.mkdir(parents=True, exist_ok=True)
        self._managed_contexts = {}
        self._managed_context_lock = Lock()
        if managed():
            for dispatch in (self.root / 'requests').glob('*/dispatch.json'):
                self._remember_managed_context(read_json(dispatch)['request_id'])
        else:
            _seal(self.root/'identity.json', dict(protocol=PROTOCOL, run_identity=run_identity))

    def _remember_managed_context(self, request_id):
        match = _CONTEXT_REQUEST.fullmatch(request_id)
        if match is not None:
            logical, plan = match.groups()
            with self._managed_context_lock:
                self._managed_contexts.setdefault(logical, set()).add(f'{logical}:context:{plan}')

    def managed_prepared_request(self, logical_request):
        with self._managed_context_lock:
            candidates = self._managed_contexts.get(logical_request, ())
            if len(candidates) > 1:
                raise UnknownRequestOutcome(f'Multiple dispatched contexts for {logical_request}')
            return next(iter(candidates), None)

    def set_control(self, control):
        if control is not None and (getattr(control,'request_identity',None) != self.run_identity or
                Path(control.root).resolve() != self.root.parent):
            raise FrozenCodeChanged('Durable transport pause control belongs to another run')
        self.control = control

    def _binding(self, client, messages, tools, request_id, tool_choice):
        from harnessad.transport import readonly
        from harnessad.transport.response_policy import response_policy_identity
        scope = _safe(deepcopy(_SCOPE.get()))
        archive = getattr(client, 'archive', None)
        binding=dict(protocol=PROTOCOL, run_identity=self.run_identity, request_id=str(request_id),
            api_scope=scope, call_identity=readonly.call_identity(client,messages,tools,request_id,tool_choice),
            config_identity=digest(client.config), wire_sha256=hashlib.sha256(encoded(_wire(client,messages,tools,tool_choice)).encode()).hexdigest(),
            archive_root=str(archive.root.resolve()) if archive is not None else None,
            archive_config_identity=getattr(archive,'config_identity',None),
            archive_execution_identity=getattr(archive,'execution_identity',None))
        if response_policy_identity() is not None:binding['response_policy']=response_policy_identity()
        return binding

    def _verify_proofs(self, body):
        for filename, checksum in body.get('archive_proofs', {}).items():
            try:
                actual = payload_sha(filename)
            except OSError as error:
                raise FrozenCodeChanged('Recovered HTTP response evidence disappeared') from error
            if actual != checksum:
                raise FrozenCodeChanged('Recovered HTTP response evidence changed')

    def _recover(self, client, binding, native=None):
        try:return self._recover_archive(client,binding,native)
        except (BudgetExceeded,FrozenCodeChanged):raise
        except (OSError,ValueError,TypeError,KeyError,StoreError) as exc:
            raise FrozenCodeChanged('Successful HTTP recovery evidence is unreadable or changed') from exc

    def _recover_archive(self, client, binding, native=None):
        archive_root = binding.get('archive_root')
        if not archive_root: return None
        root = Path(archive_root)
        if native is None:
            from harnessad.transport.request_index import iter_attempts
            rows=[metadata for metadata in iter_attempts(root) if metadata['request_id']==binding['request_id']]
        else:
            rows=[native[0]]
        expected = dict(binding['api_scope']); expected.pop('root',None)
        expected.setdefault('agent',inferred_agent(binding['request_id'],'llm'))
        expected.setdefault('authority','infrastructure')
        matches = []
        for metadata in rows:
            relative=metadata['folder']
            if (metadata.get('config_identity') != binding['archive_config_identity'] or
                    metadata.get('execution_identity') != binding['archive_execution_identity'] or
                    any(metadata.get(key) != value for key,value in expected.items())): continue
            folder = (root/relative).resolve()
            if not folder.is_relative_to(root): raise FrozenCodeChanged('HTTP recovery path escaped archive')
            request_path, outcome_path, response_path = (folder/name for name in ('request.json','outcome.json','response.json'))
            request = read_record(request_path)
            stable = set(expected) | {'request_id','config_identity','execution_identity','attempt_id'}
            if request.get('metadata') is None or any(request['metadata'].get(key) != metadata.get(key) for key in stable):
                raise FrozenCodeChanged('HTTP recovery request metadata changed')
            if (request['metadata'].get('request_id') != binding['request_id'] or
                    request.get('wire_sha256') != binding['wire_sha256']): continue
            if not outcome_path.exists(): continue
            outcome = read_record(outcome_path)
            if outcome.get('attempt_id') != metadata.get('attempt_id'):
                raise FrozenCodeChanged('HTTP recovery outcome belongs to another attempt')
            if outcome.get('status') != 'http_success': continue
            if not payload_exists(response_path):
                raise ResponsePayloadMissing('The provider returned a result, but task response payloads were never committed')
            policy_proof={}
            if binding.get('response_policy') is not None:
                dispatch_path=folder/'dispatch.json'
                if not dispatch_path.exists():continue
                dispatch=read_record(dispatch_path)
                if dispatch.get('attempt_id')!=metadata.get('attempt_id'):
                    raise FrozenCodeChanged('Recovered response policy receipt belongs to another HTTP attempt')
                if dispatch.get('transport_policy',{}).get('response_policy')!=binding['response_policy']:continue
                policy_proof={str(dispatch_path):sha(dispatch_path)}
            response = read_record(response_path)
            if not 200 <= response.get('http_status',0) < 300: continue
            from harnessad.transport.responses_archive import verify_http
            value,blob_proofs = verify_http(client.config,request,response,outcome,root)
            proofs = {str(path):payload_sha(path) for path in (request_path,outcome_path,response_path)}
            proofs.update(policy_proof)
            proofs.update(blob_proofs)
            matches.append((value,proofs,metadata.get('billing_id')))
        if len(matches) > 1:
            raise FrozenCodeChanged('More than one successful HTTP execution matches one durable request')
        if not matches: return None
        response, proofs, billing_id = matches[0]
        if billing_id and getattr(client,'budget',None) is not None:
            client.budget.record(billing_id,response,client.config)
        return dict(response=response, archive_proofs=proofs, recovered_from_http=True)

    def _native_frontier(self, path, binding):
        from harnessad.transport import request_frontier
        if not path.exists():return None
        pointer=request_frontier.read(path)
        root=Path(binding['archive_root']).resolve()
        folder=root/pointer['folder'];request_path=folder/'request.json'
        if (pointer.get('input_identity') != digest(binding) or not folder.is_relative_to(root) or
                folder.resolve() != folder or request_path.is_symlink() or
                pointer['request'] != request_frontier.reference(request_path)):
            raise FrozenCodeChanged('Module native attempt does not match its durable frontier')
        request=read_record(request_path);metadata=request['metadata']
        expected=dict(binding['api_scope']);expected.pop('root',None)
        if (metadata.get('attempt_id') != pointer['attempt_id'] or metadata.get('folder') != pointer['folder'] or
                metadata.get('request_id') != binding['request_id'] or
                metadata.get('config_identity') != binding['archive_config_identity'] or
                metadata.get('execution_identity') != binding['archive_execution_identity'] or
                request.get('wire_sha256') != binding['wire_sha256'] or
                any(metadata.get(key) != item for key, item in expected.items())):
            raise FrozenCodeChanged('Module native attempt changed its request binding')
        outcome_path=folder/'outcome.json'
        outcome=read_record(outcome_path) if outcome_path.is_file() else None
        if outcome is not None and any(outcome.get(key)!=metadata.get(key) for key in (
                'attempt_id','request_id','billing_id','folder','config_identity','execution_identity',*expected)):
            raise FrozenCodeChanged('Module native outcome belongs to another attempt')
        return metadata,outcome,folder

    def _frontier_link(self, folder, binding, attempt):
        link=dict(folder=str(folder),request_id=binding['request_id'],input_identity=digest(binding),attempt=attempt.name)
        return dict(link,retry_id=digest(link))

    def _verify_previous_frontier(self, frontier, folder):
        if frontier.link is None or frontier.link.get('folder')==str(folder):return
        if frontier.retry is not None:
            raise FrozenCodeChanged('Selected module retry did not reach its exact failed transport request')
        previous=Path(frontier.link['folder'])
        if previous.parent!=self.root/'requests' or previous.resolve()!=previous:
            raise FrozenCodeChanged('Module pending request escaped the run durable archive')
        identity=frontier.link['input_identity'];attempt=frontier.link['attempt']
        for closed in (previous/'response.json',previous/'not_sent'/attempt,previous/'known_failure'/attempt):
            if payload_exists(closed):
                saved = _read(closed)
                if saved.get('input_identity') != identity:
                    raise FrozenCodeChanged('Module previous transport receipt changed')
                self._verify_proofs(saved)
                return
        raise UnknownRequestOutcome('Module pending transport must close before another request can start')

    def complete(self, client, messages, tools, request_id, send, *, tool_choice=None, retry_origin=None):
        if managed():
            config = getattr(client, 'config', {})
            retries = config.get('timeout_retries', 0)
            return self._complete_managed(request_id, send, timeout_retries=retries)
        policy=getattr(self,'unknown_retry',None)
        if policy is not None and not buffering():
            return policy.complete(self,client,messages,tools,request_id,
                lambda **options:self._complete_once(client,messages,tools,request_id,send,
                    tool_choice=tool_choice,**options),tool_choice=tool_choice,origin=retry_origin)
        if retry_origin is not None:
            raise FrozenCodeChanged('Imported unknown retry requires its explicit run authorization')
        return self._complete_once(client,messages,tools,request_id,send,tool_choice=tool_choice)

    def _complete_managed(self, request_id, send, *, timeout_retries=0):
        from http.client import HTTPException
        from urllib.error import URLError
        from harnessad.transport.openai_sdk import KnownRequestNotSentError
        from harnessad.transport.preflight import APIConfigurationNotSentError

        if type(timeout_retries) is not int or not 0 <= timeout_retries <= 3:
            raise ValueError('timeout_retries must be an integer from 0 to 3')
        request_id = str(request_id)
        name = quote(request_id, safe='')
        slot = name if len(name) < 180 else digest(request_id)
        folder = self.root / 'requests' / ('request-' + slot)
        folder.mkdir(parents=True, exist_ok=True)
        response_path = folder / 'response.json'
        failure_path = folder / 'failure.json'
        dispatch = folder / 'dispatch.json'

        def finish(path, data):
            if not stage_bytes(path, (encoded(data) + '\n').encode()):
                write_json(path, data)

        with (folder / '.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if payload_exists(response_path):
                return json.loads(read_bytes(response_path))['response']
            if payload_exists(failure_path):
                details = json.loads(read_bytes(failure_path))['details']
                raise APIHTTPFailure('Recorded provider HTTP failure', details)
            previous = read_json(dispatch) if dispatch.is_file() else {}
            while True:
                number = previous.get('attempt', 0)
                retries_used = previous.get('timeout_retries_used', 0)
                if number:
                    rejected = folder / f'balance-rejected-{number:04d}.json'
                    if (folder / f'timeout-{number:04d}.json').is_file():
                        if retries_used >= timeout_retries:
                            raise ManagedProviderOutcomeUnknown(request_id,
                                f'Provider outcome is unknown after a timeout for {request_id} '
                                f'({retries_used} timeout retransmissions used)')
                        retries_used += 1
                    elif self.key_pool is not None and rejected.is_file():
                        rejection = read_json(rejected)
                        old_slot = previous.get('credential_slot')
                        if rejection != {'http_status': 402, 'credential_slot': old_slot}:
                            raise FrozenCodeChanged('DeepSeek balance rejection does not match its dispatch')
                        self.key_pool.reject(old_slot)
                    elif not payload_exists(folder / f'not_sent-{number:04d}.json'):
                        raise ManagedProviderOutcomeUnknown(request_id)
                    history = folder / f'dispatch-{number:04d}.json'
                    if not history.is_file():
                        write_json(history, previous)
                number += 1
                dispatch_record = {'request_id': request_id, 'attempt': number}
                if retries_used:
                    dispatch_record['timeout_retries_used'] = retries_used
                credential_slot = None
                if self.key_pool is not None:
                    credential_slot = self.key_pool.current()
                    dispatch_record['credential_slot'] = credential_slot
                write_json(dispatch, dispatch_record)
                self._remember_managed_context(request_id)
                token = _MANAGED_DISPATCH_ATTEMPT.set(number - 1)
                try:
                    response = send(credential_slot) if credential_slot is not None else send()
                except ManagedRequestTimeout as exc:
                    write_json(folder / f'timeout-{number:04d}.json', {
                        'attempt_id': exc.attempt_id, 'billing_id': exc.billing_id, 'not_sent': exc.not_sent,
                    })
                    previous = dispatch_record
                    continue
                except (APIConfigurationNotSentError, BudgetExceeded, DetectionDispatchBlocked,
                        KnownRequestNotSentError, Paused, PauseRequested) as exc:
                    finish(folder / f'not_sent-{number:04d}.json', {'reason': type(exc).__name__})
                    raise
                except Exception as exc:
                    details = _http_failure_details(exc)
                    if details is None:
                        if type(exc) is UnknownRequestOutcome or isinstance(exc, (ConnectionError, TimeoutError,
                                                                                  URLError, HTTPException)):
                            raise ManagedProviderOutcomeUnknown(request_id) from exc
                        raise UnknownRequestOutcome(f'Provider outcome is unknown for {request_id}') from exc
                    provider = details.get('provider', details)
                    if credential_slot is not None and provider['http_status'] == 402:
                        write_json(folder / f'balance-rejected-{number:04d}.json',
                                   {'http_status': 402, 'credential_slot': credential_slot})
                        previous = dispatch_record
                        continue
                    finish(failure_path, {'details': {'http_status': provider['http_status']}})
                    raise
                finally:
                    _MANAGED_DISPATCH_ATTEMPT.reset(token)
                if not isinstance(response, dict) or not response.get('choices'):
                    raise ManagedProviderOutcomeUnknown(request_id,
                        f'Provider did not return a complete result for {request_id}')
                finish(response_path, {'response': response})
                return response

    def _complete_once(self, client, messages, tools, request_id, send, *, tool_choice=None,
                       retry_claim=None, track_native=False):
        from harnessad.transport import request_frontier
        binding = self._binding(client,messages,tools,request_id,tool_choice)
        key = digest(dict(run_identity=self.run_identity,request_id=str(request_id),api_scope=binding['api_scope']))
        folder = self.root/'requests'/key; folder.mkdir(parents=True,exist_ok=True)
        frontier=request_frontier.CURRENT.get()
        with (folder/'.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            _seal(folder/'input.json',dict(input_identity=digest(binding),binding=binding))
            response_path = folder/'response.json'
            if payload_exists(response_path):
                saved = _read(response_path)
                if saved.get('input_identity') != digest(binding):
                    raise FrozenCodeChanged('Durable response input changed')
                self._verify_proofs(saved)
                _normalized(saved['response'])
                return saved['response']
            if frontier is None and request_frontier.stage_active():
                raise FrozenCodeChanged('Maintenance stage transport lacks its module pending request')
            if frontier is not None:self._verify_previous_frontier(frontier,folder)
            attempts = sorted((folder/'prepared').glob('*.json'))
            selected_retry=False
            authorized_unknown=False
            if attempts:
                previous = attempts[-1]; prepared = _read(previous)
                if prepared.get('input_identity') != digest(binding):
                    raise FrozenCodeChanged('Prepared durable request changed')
                safe = folder/'not_sent'/previous.name
                known = folder/'known_failure'/previous.name
                native=None
                if not payload_exists(safe) and not payload_exists(known):
                    if frontier is not None:
                        native=self._native_frontier(folder/'native'/previous.name,binding)
                    recovered = (self._recover(client,binding,native) if frontier is None or native is not None else None)
                    if recovered is not None:
                        _seal(response_path,dict(input_identity=digest(binding),**recovered),buffered=True)
                        return recovered['response']
                    provider_result = folder/'provider_result'/previous.name
                    if payload_exists(provider_result):
                        if _read(provider_result).get('input_identity') != digest(binding):
                            raise FrozenCodeChanged('Provider completion belongs to a different request')
                        raise ResponsePayloadMissing('The provider returned a result, but task response payloads were never committed; request '+key)
                    outcome=native[1] if native is not None else None
                    if outcome and outcome.get('status')=='http_error' and type(outcome.get('http_status')) is int:
                        _seal(known,dict(input_identity=digest(binding),status='known_response_error',
                            error_type='ArchivedHTTPFailure',details=dict(http_status=outcome['http_status'])))
                    elif retry_claim is not None and self.unknown_retry.allow_retry(retry_claim,binding,previous):
                        authorized_unknown=True
                    else:
                        raise UnknownRequestOutcome('Prepared model request has no proven response; request '+key)
                if not authorized_unknown:
                    is_safe = payload_exists(safe)
                    closed = _read(safe if is_safe else known)
                    if closed.get('input_identity') != digest(binding):
                        raise FrozenCodeChanged('Durable failure receipt changed')
                    if is_safe and closed.get('reason')=='host_verified_no_model_post':
                        from harnessad.transport.openai_sdk import verified_not_sent
                        if not verified_not_sent(closed.get('send_evidence'),binding['wire_sha256']):
                            raise FrozenCodeChanged('Known-not-sent evidence changed')
                        self._verify_proofs(closed)
                    if not is_safe and closed.get('status') != 'known_response_error':
                        raise FrozenCodeChanged('Known HTTP failure receipt changed')
                    if not is_safe and getattr(client, 'replay_known_http_failure', False):
                        details = closed.get('details', {})
                        status = details.get('provider', details).get('http_status')
                        if type(status) is not int or not 400 <= status < 600:
                            raise FrozenCodeChanged('Known HTTP failure is missing provider status')
                        raise APIHTTPFailure('Provider returned HTTP ' + str(status), details)
                    if frontier is not None and not is_safe:
                        if native is None:native=self._native_frontier(folder/'native'/previous.name,binding)
                        outcome=native[1] if native is not None else None
                        details=closed.get('details',{});code=details.get('provider',details).get('http_status')
                        if (not outcome or outcome.get('status')!='http_error' or outcome.get('http_status')!=code or
                                not payload_exists(native[2]/'response.json') or
                                read_record(native[2]/'response.json').get('http_status')!=code):
                            raise UnknownRequestOutcome('Module HTTP failure is missing its exact provider outcome')
                        link=self._frontier_link(folder,binding,previous)
                        if frontier.retry!=link or type(code) is not int or not 400 <= code < 600:
                            raise APIHTTPFailure('Module request failed with HTTP '+str(code),details)
                        selected_retry=True
            if frontier is not None and frontier.retry is not None and not selected_retry:
                raise FrozenCodeChanged('Selected module pending request has no authorized retryable HTTP failure')
            if self.control is not None: self.control.check()
            from harnessad.transport.preflight import connection_settings, APIConfigurationNotSentError
            connection_settings(client.config)
            path = folder/'prepared'/f'{len(attempts)+1:06d}.json'
            if retry_claim is not None:self.unknown_retry.before_prepare(retry_claim,binding,path)
            _seal(path,dict(input_identity=digest(binding),request_id=str(request_id)))
            try:
                if frontier is None:
                    if track_native:
                        with request_frontier.native_attempt(folder/'native'/path.name,binding):response=send()
                    else:response = send()
                else:
                    frontier.advance(self._frontier_link(folder,binding,path))
                    if selected_retry:frontier.consume_retry()
                    with request_frontier.native_attempt(folder/'native'/path.name,binding):
                        response = send()
            except Paused:
                _seal(folder/'not_sent'/path.name,dict(input_identity=digest(binding),reason='pause_before_send'),buffered=True)
                raise
            except BudgetExceeded:
                _seal(folder/'not_sent'/path.name,dict(input_identity=digest(binding),reason='budget_rejected_before_send'),buffered=True)
                raise
            except DetectionDispatchBlocked as exc:
                _seal(folder/'not_sent'/path.name,dict(input_identity=digest(binding),
                    reason='host_detection_failure_before_send',operation=exc.operation,error_type=exc.error_type),buffered=True)
                raise
            except APIConfigurationNotSentError as exc:
                _seal(folder/'not_sent'/path.name,dict(input_identity=digest(binding),
                    reason=exc.reason,status=exc.classification,missing_fields=list(exc.missing_fields)),buffered=True)
                raise
            except BaseException as exc:
                from harnessad.transport.openai_sdk import KnownRequestNotSentError, verified_not_sent
                if (isinstance(exc,KnownRequestNotSentError) and
                        verified_not_sent(exc.send_evidence,binding['wire_sha256']) and exc.archive_proofs):
                    self._verify_proofs(dict(archive_proofs=exc.archive_proofs))
                    _seal(folder/'not_sent'/path.name,dict(input_identity=digest(binding),
                        reason='host_verified_no_model_post',status='known_not_sent',
                        error_type=type(exc).__name__,send_evidence=exc.send_evidence,
                        archive_proofs=exc.archive_proofs),buffered=True)
                    raise
                details = _http_failure_details(exc)
                if details is not None:
                    if buffering():
                        _seal(folder/'known_failure_details'/path.name,details,buffered=True)
                        provider = details.get('provider',details)
                        details = dict(http_status=provider['http_status'])
                    _seal(folder/'known_failure'/path.name,dict(input_identity=digest(binding),
                        status='known_response_error',error_type=type(exc).__name__,details=details),buffered=True)
                    raise
                _seal(folder/'unknown'/path.name,dict(input_identity=digest(binding),error_type=type(exc).__name__),buffered=True)
                if isinstance(exc,FrozenCodeChanged): raise
                raise UnknownRequestOutcome('Model request outcome is unknown; request '+key) from exc
            if not isinstance(response,dict) or not response.get('choices'):
                raise UnknownRequestOutcome('Model response is not complete; request '+key)
            _normalized(response)
            if buffering():
                _seal(folder/'provider_result'/path.name,dict(input_identity=digest(binding),
                    status='provider_response_received',response_identity=digest(response)),buffered=True)
            _seal(response_path,dict(input_identity=digest(binding),response=response,archive_proofs={},
                recovered_from_http=False),buffered=True)
            return response
