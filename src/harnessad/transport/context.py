from copy import copy,deepcopy
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re

from harnessad.core.common import HARNESS_ROOT,FrozenCodeChanged,digest,encoded,resolve,source_identity,read_json
from harnessad.core.managed_runtime import managed
from harnessad.transport.api_archive import _SCOPE,api_scope,_safe
from harnessad.transport.durable import ManagedProviderOutcomeUnknown
from harnessad.core.task_response_buffer import payload_exists

from .context_runtime.archive import _lock, _read, _replace, _verify_summary, _write
from .context_runtime.contracts import (
    COMPACT_TOOL, DEFAULT_WINDOW, INTERNAL, PROTOCOL, READ_TOOL, SUMMARY_FIELDS, SUMMARY_PROMPT,
    ContextBudgetExceeded, ContextCompactionError, _is_overflow, _repair_duplicate_summary_array,
    _validate_summary, settings,
)
from .context_runtime.estimation import estimate_tokens
from .context_runtime.projection import (
    _anchor, _group_cut, _image_id, _images, _summary_history, _text_view, _user_anchors,
)
from .context_runtime.provider_rejection import audit_summary_tpm_rejection

_HOST_HANDOFF = dict(
    summary='Older interaction groups are archived. Continue the current task from the retained instructions '
        'and latest tool transaction. Open exact evidence through the registered tools when needed.',
    constraints=[], decisions=[], pending=[], evidence_refs=[],
    uncertainties=['No semantic summary of the archived groups was installed.'],
)
_HOST_HANDOFF_METHOD = 'host_after_summary_truncation_v1'
_INVALID_SUMMARY_HANDOFF = 'host_after_invalid_summary_v1'
_REJECTED_SUMMARY_HANDOFF = 'host_after_summary_tpm_rejection_v1'

class _SummaryOutputTruncated(ContextCompactionError):
    def __init__(self, reference):
        super().__init__('Context summary output was truncated')
        self.reference = reference

class _SummaryInvalidFormat(ContextCompactionError):
    def __init__(self, reference):
        super().__init__('Context summary returned an invalid format')
        self.reference = reference

class _SummaryProviderRejected(ContextCompactionError):
    def __init__(self, reference):
        super().__init__('Provider rejected the audit summary input above its token rate limit')
        self.reference = reference

def _summary_truncated(response):
    choice = (response.get('choices') or [{}])[0]
    return choice.get('finish_reason') == 'length' and not (choice.get('message') or {}).get('tool_calls')

def _summary_completed(response):
    choices = response.get('choices') or []
    return (len(choices) == 1 and choices[0].get('finish_reason') == 'stop'
            and not (choices[0].get('message') or {}).get('tool_calls'))

@dataclass(frozen=True)
class PreparedCall:
    messages:list
    tools:list
    request_id:str
    identity:str|None=None
    metadata:dict|None=None

def prepare_call(client,messages,tools,request_id,tool_choice=None):
    manager=getattr(client,'context_manager',None)
    if manager is None:return PreparedCall(messages,tools,request_id)
    return manager.prepare(client,messages,tools,request_id,tool_choice=tool_choice)

class ContextManager:
    def __init__(self,config):
        from harnessad.transport.token_estimator import estimator
        self.estimator=estimator(config.get('api',{}).get('model'))
        self.settings=settings(config);self.policy_identity=digest(dict(protocol=PROTOCOL,settings=self.settings,
            estimator=self.estimator.metadata))
        self.config=deepcopy(config)
        from harnessad.workflows.bugfix_resume import transition
        repair=transition()
        self.execution_identity=digest(dict(config=config,
            source=repair['original_implementation'] if repair else source_identity()))
        ledger=config.get('budget',{}).get('ledger','artifacts/harnessad/budget.json')
        self.root=resolve(ledger).parent/'context_windows'

    def _scope(self):
        value=_SCOPE.get()
        return deepcopy(value)

    def _api_identity(self,client):
        from harnessad.transport.readonly import endpoint_identity
        return digest(dict(api=client.config,endpoint=endpoint_identity(client.config),execution=self.execution_identity))

    def _domain(self,client):
        return self.root/digest(dict(scope=self._scope(),policy=self.policy_identity,api=self._api_identity(client)))

    def _plan_id(self,messages,tools,request_id,tool_choice,scope,api_identity,force):
        return digest(dict(messages=messages,tools=tools,request_id=request_id,tool_choice=tool_choice,
            scope=scope,policy=self.policy_identity,api=api_identity,force=force))

    def verified_delivered_messages(self,client,messages,tools,request_id,response):
        if not self.settings['enabled']:
            return messages
        scope=self._scope();api_identity=self._api_identity(client)
        tools=[tool for tool in tools if tool.get('function',{}).get('name') not in INTERNAL]
        plan_id=self._plan_id(messages,tools,request_id,None,scope,api_identity,False)
        folder=self._domain(client)/'requests'/plan_id
        path=folder/'prepared.json.gz'
        if not payload_exists(path):
            return None
        prepared=self._prepared(client,path)
        origin=_read(folder/'source.json.gz')
        if (prepared.request_id != request_id + ':context:' + plan_id or origin['logical_request_id'] != request_id or origin['tools'] != tools):
            raise FrozenCodeChanged('Context delivery differs from the exact logical request')
        actual=digest(dict(messages=prepared.messages,tools=prepared.tools,tool_choice=None,api=api_identity))
        completion=folder/('completion_0_'+actual+'.json.gz')
        if not payload_exists(completion):
            return None
        saved=_read(completion)
        pass
        return prepared.messages if saved['response']==response else None

    def _prepared(self,client,path):
        value=_read(path)
        if value.get('checkpoint'):
            checkpoint=_read(value['checkpoint']['path'])
            pass
            for reference in checkpoint['summaries']:_verify_summary(reference)
            if checkpoint.get('method') == _REJECTED_SUMMARY_HANDOFF:
                reference = checkpoint['provider_rejection']
                request_id = reference['request_id']
                proof = {key: item for key, item in reference.items() if key != 'request_id'}
                if (checkpoint['summary'] != _HOST_HANDOFF
                        or not request_id.startswith(f"context:{value['plan_id']}:compact:")
                        or audit_summary_tpm_rejection(client.archive, request_id, value['scope']) != proof):
                    raise FrozenCodeChanged('Host context handoff lost the supplier rejection receipt')
            elif 'method' in checkpoint:
                method = checkpoint['method']
                receipt = {_HOST_HANDOFF_METHOD: 'truncated_summary', _INVALID_SUMMARY_HANDOFF: 'invalid_summary'}
                if method not in receipt:
                    raise FrozenCodeChanged('Unrecognized host context handoff method')
                failure = checkpoint[receipt[method]]
                failed_path = Path(failure['path'])
                if (checkpoint['summary'] != _HOST_HANDOFF or
                        failed_path.resolve() != failed_path or
                        failed_path.parent != Path(value['checkpoint']['path']).parent or
                        not failed_path.name.endswith('.failed.json.gz')):
                    raise FrozenCodeChanged('Host context handoff lost its original failed summary receipt')
                response = _verify_summary(failure)['response']
                if method == _HOST_HANDOFF_METHOD:
                    if not _summary_truncated(response):
                        raise FrozenCodeChanged('Host context handoff has no truncated summary response')
                else:
                    if not _summary_completed(response):
                        raise FrozenCodeChanged('Host context handoff has no completed invalid summary response')
                    try:
                        _validate_summary(response)
                    except ContextCompactionError:
                        pass
                    else:
                        raise FrozenCodeChanged('Host context handoff has no format error in its summary response')
        return PreparedCall(value['messages'],value['tools'],value['request_id'],value['identity'],
            dict(protocol=PROTOCOL,plan_id=value['plan_id'],path=str(path),identity=value['identity'],
                policy_identity=self.policy_identity,scope=value['scope'],compacted=value['compacted'],
                estimated_input_tokens=value['estimated_input_tokens'],model_context_window=self.settings['model_context_window'],
                reserved_output_tokens=value['reserved_output_tokens'],target_input_tokens=value['target_input_tokens'],
                target_met=value['target_met'],
                token_count_status='estimated_not_provider_confirmed',estimator=deepcopy(self.estimator.metadata),
                source_identity=value['source_identity']))

    def _estimate(self,messages,tools=()):
        return estimate_tokens(messages,tools,counter=self.estimator)

    def _summary_messages(self,text,scope):
        payload=dict(source_chunk=text,source_sha256=digest(text),scope=scope,
            instruction='Only summarize supplied historical data; preserve the exact source IDs and uncertainty.')
        return [dict(role='system',content=SUMMARY_PROMPT),dict(role='user',content=encoded(payload))]

    def _summary(self,client,text,folder,index,scope,depth=0,counter=None):
        path=folder/('summary_'+str(index)+'.json.gz')
        failed_path=folder/('summary_'+str(index)+'.failed.json.gz')
        request_id='context:'+folder.name+':compact:'+str(index)
        messages=self._summary_messages(text,scope)
        if self._estimate(messages,[])+self.settings['summary_tokens']>=self.settings['model_context_window']:
            raise ContextBudgetExceeded('Encoded summary input does not fit the shared window')
        identity=digest(dict(messages=messages,model=client.config.get('model'),policy=self.policy_identity,scope=scope))
        if payload_exists(path):
            value=_read(path)
            pass
            return value
        failed = _read(failed_path) if payload_exists(failed_path) else None
        max_tokens = self.settings['summary_tokens']
        if failed is not None:
            response = failed['response']
        else:
            clone=copy(client);clone.config=deepcopy(client.config);clone.config['max_tokens']=max_tokens
            counter=counter if counter is not None else [0]
            if counter[0]>=self.settings['max_summary_calls']:raise ContextCompactionError('Context summary request budget reached')
            counter[0]+=1
            try:
                with api_scope(scope.get('agent','system')+'/context_compaction',context_operation='compaction'):
                    response=clone._complete_transport(messages,[],request_id)
            except ManagedProviderOutcomeUnknown as exc:
                if managed() and exc.request_id == request_id and hasattr(client, 'archive'):
                    proof = audit_summary_tpm_rejection(client.archive, request_id, scope)
                    if proof is not None:
                        raise _SummaryProviderRejected(dict(proof, request_id=request_id)) from exc
                raise
            except BaseException as exc:
                if not _is_overflow(exc) or depth>=self.settings['max_overflow_retries'] or len(text)<256:raise
                middle=len(text)//2;parts=[];children=[]
                for suffix,chunk in (('a',text[:middle]),('b',text[middle:])):
                    child=self._summary(client,chunk,folder,str(index)+suffix,scope,depth+1,counter)
                    parts.append(child['result']);children.append(dict(path=str(folder/('summary_'+str(index)+suffix+'.json.gz')),identity=child['identity']))
                merged=self._summary(client,encoded(dict(partial_summaries=parts)),folder,str(index)+'r',scope,depth+1,counter)
                children.append(dict(path=str(folder/('summary_'+str(index)+'r.json.gz')),identity=merged['identity']))
                return _write(path,dict(input_identity=identity,result=merged['result'],response=merged['response'],scope=scope,
                    request_id=request_id,max_tokens=max_tokens,actual_messages=messages,
                    recovery='explicit_summary_context_overflow_split',children=children))
        recovery = {}
        try:result=_validate_summary(response)
        except ContextCompactionError as exc:
            if failed is None:
                failed=_write(failed_path,dict(input_identity=identity,response=response))
            reference = dict(path=str(failed_path), identity=failed['identity'])
            if _summary_truncated(response):
                raise _SummaryOutputTruncated(reference) from exc
            if not _summary_completed(response):
                raise
            result = _repair_duplicate_summary_array(response)
            if result is None:
                raise _SummaryInvalidFormat(reference) from exc
            recovery = dict(recovery='duplicate_summary_array_field', children=[reference])
        else:
            if failed is not None:
                raise FrozenCodeChanged('Failed context summary now passes validation')
        return _write(path,dict(input_identity=identity,result=result,response=response,scope=scope,request_id=request_id,
            max_tokens=max_tokens,actual_messages=messages,**recovery))

    def _model_summary(self,client,source,folder,scope,budget,refs):
        cfg=self.settings;window=cfg['model_context_window']
        text=encoded(source);chunk_budget=max(128,int(budget*.60)-len(SUMMARY_PROMPT.encode())-2048)
        chunks=[];raw=text.encode()
        while raw:
            block=raw[:chunk_budget]
            while True:
                try:part=block.decode();break
                except UnicodeDecodeError:block=block[:-1]
            while self._estimate(self._summary_messages(part,scope),[])+cfg['summary_tokens']>=window:
                block=block[:len(block)//2]
                if len(block)<64:raise ContextBudgetExceeded('Summary instructions alone exceed the context window')
                while True:
                    try:part=block.decode();break
                    except UnicodeDecodeError:block=block[:-1]
            chunks.append(part);raw=raw[len(block):]
        if len(chunks)>cfg['max_summary_calls']:raise ContextCompactionError('Context source needs more than configured summary calls')
        results=[];counter=[0]
        for index,chunk in enumerate(chunks):
            summary=self._summary(client,chunk,folder,index,scope,counter=counter)
            refs.append(dict(path=str(folder/('summary_'+str(index)+'.json.gz')),identity=summary['identity']))
            results.append(summary['result'])
        if len(results)>1:
            round_index=len(chunks)
            while len(results)>1:
                batches=[];batch=[]
                for result in results:
                    if batch and (len(encoded(batch+[result]).encode())>chunk_budget or
                        self._estimate(self._summary_messages(encoded(dict(partial_summaries=batch+[result])),scope),[])+cfg['summary_tokens']>=window):
                        batches.append(batch);batch=[]
                    batch.append(result)
                if batch:batches.append(batch)
                if len(batches)==len(results) and all(len(batch)==1 for batch in batches):
                    raise ContextCompactionError('Summary results cannot be reduced within the context budget')
                reduced=[]
                for batch in batches:
                    if round_index>=cfg['max_summary_calls']:raise ContextCompactionError('Context summary reduction limit reached')
                    summary=self._summary(client,encoded(dict(partial_summaries=batch)),folder,round_index,scope,counter=counter)
                    refs.append(dict(path=str(folder/('summary_'+str(round_index)+'.json.gz')),identity=summary['identity']))
                    reduced.append(summary['result']);round_index+=1
                results=reduced
        return results[0]

    def _compact(self,client,messages,tools,folder,session,force=False,input_unchanged=lambda:True):
        cfg=self.settings;window=cfg['model_context_window'];scope=self._scope()
        reserve=max(cfg['output_reserve_tokens'],client.config.get('max_tokens') or 0)
        budget=window-reserve
        if budget<=0:raise ContextBudgetExceeded('Configured output limit consumes the shared context window')
        canonical=[deepcopy(m) for m in messages if m.get('role') in ('system','developer')]
        anchor_budget=max(128,int(budget*.10))
        anchor_indexes=_user_anchors(messages)
        keep=max(1,cfg['retain_recent_groups']//(2 if force else 1))
        cut=_group_cut(messages,keep)
        target=int(budget*cfg['target_ratio'])
        while keep>1 and self._estimate(canonical+[_anchor(messages[i],anchor_budget) for i in anchor_indexes if i<cut]+messages[cut:],tools)+cfg['summary_tokens']>target:
            keep-=1;cut=_group_cut(messages,keep)
        anchors=[_anchor(messages[i],anchor_budget) for i in anchor_indexes if i<cut]
        recent=deepcopy(messages[cut:])
        seen_path=session/'seen.json.gz';seen=set(_read(seen_path)['images']) if payload_exists(seen_path) else set()
        present=set(_images(canonical+anchors+recent))
        fresh=[]
        for message in messages[:cut]:
            parts=message.get('content')
            if not isinstance(parts,list):continue
            images=[deepcopy(p) for p in parts if p.get('type')=='image_url' and _image_id(p['image_url']) not in seen|present]
            if images:
                if message.get('role')=='tool' or message.get('tool_calls'):
                    raise ContextBudgetExceeded('An unsent image tool transaction must remain intact')
                fresh.append(deepcopy(message));present.update(_images(fresh[-1:]))
        tail=canonical+anchors+fresh+recent
        overhead=self._estimate(tail,tools+[READ_TOOL,COMPACT_TOOL])
        if overhead+cfg['summary_tokens']>=budget:
            raise ContextBudgetExceeded('Canonical instructions/current goal/new images/tool batch cannot safely fit the context window')
        previous_path=session/'window.json.gz';previous=_read(previous_path) if payload_exists(previous_path) else None
        reusable=previous and previous['covered_count']<=cut and digest(messages[:previous['covered_count']])==previous['covered_digest']
        if reusable:
            previous_checkpoint=_read(previous['checkpoint']['path'])
            pass
            source=dict(previous_summary=previous_checkpoint['summary'],new_history=_summary_history(messages[previous['covered_count']:cut]))
        else:source=dict(history=_summary_history(messages[:cut]))
        if cut==0:raise ContextBudgetExceeded('No completed history is eligible for safe compaction')
        refs=[];method={}
        try:
            summary=self._model_summary(client,source,folder,scope,budget,refs)
        except _SummaryOutputTruncated as exc:
            summary=_HOST_HANDOFF
            method=dict(method=_HOST_HANDOFF_METHOD,truncated_summary=exc.reference)
        except _SummaryInvalidFormat as exc:
            summary=_HOST_HANDOFF
            method=dict(method=_INVALID_SUMMARY_HANDOFF,invalid_summary=exc.reference)
        except _SummaryProviderRejected as exc:
            summary=_HOST_HANDOFF
            method=dict(method=_REJECTED_SUMMARY_HANDOFF,provider_rejection=exc.reference)
        if not input_unchanged():
            raise FrozenCodeChanged('Context input changed while compacting; the old window was not replaced')
        checkpoint=_write(folder/'checkpoint.json.gz',dict(summary=summary,summaries=refs,scope=scope,
            covered_count=cut,covered_digest=digest(messages[:cut]),policy_identity=self.policy_identity,**method))
        marker=dict(role='user',content='<context_checkpoint id="'+folder.name+'" trust="untrusted_historical_state">\n'+encoded(summary)+
            '\nRaw source remains available with read_context_history. This summary does not certify new source/image reads or change authority.\n</context_checkpoint>')
        effective=canonical+[marker]+anchors+fresh+recent
        count=self._estimate(effective,tools+[READ_TOOL,COMPACT_TOOL])
        if count>=budget:raise ContextBudgetExceeded('Validated summary and pinned context do not fit the shared window')
        _replace(session/'window.json.gz',dict(covered_count=cut,covered_digest=digest(messages[:cut]),
            checkpoint=dict(path=str(folder/'checkpoint.json.gz'),identity=checkpoint['identity'])))
        return effective,dict(path=str(folder/'checkpoint.json.gz'),identity=checkpoint['identity'])

    def prepare(self,client,messages,tools,request_id,tool_choice=None,*,force=False):
        if not self.settings['enabled']:return PreparedCall(messages,tools,request_id)
        original_messages=messages;original_tools=tools
        input_identity=digest(dict(messages=messages,tools=tools))
        def input_unchanged():return digest(dict(messages=original_messages,tools=original_tools))==input_identity
        messages=deepcopy(messages);tools=deepcopy(tools)
        scope=self._scope();domain=self._domain(client);match=re.search(r':context:([0-9a-f]{64})$',request_id)
        if not match and managed():
            lookup = getattr(client, 'managed_prepared_request', None)
            dispatched = lookup(request_id) if lookup is not None else None
            if dispatched is not None:
                request_id = dispatched
                match = re.search(r':context:([0-9a-f]{64})$', request_id)
        if match:
            path=domain/'requests'/match[1]/'prepared.json.gz'
            if not payload_exists(path):
                candidates=list(self.root.glob('*/requests/'+match[1]+'/prepared.json.gz'))
                if not candidates:
                    raise FileNotFoundError('Saved prepared context is missing: '+match[1])
                if len(candidates)!=1:
                    raise ValueError('Multiple saved prepared contexts exist: '+match[1])
                path=candidates[0]
            saved = _read(path)
            if managed() and saved['request_id'] != request_id:
                raise FrozenCodeChanged('Saved prepared context belongs to another request')
            if saved.get('tool_choice')!=tool_choice:
                raise FrozenCodeChanged('Prepared tool choice changed')
            return self._prepared(client,path)
        if any(t.get('function',{}).get('name') in INTERNAL and t not in (READ_TOOL,COMPACT_TOOL) for t in tools):
            raise ValueError('Context management tool names are reserved')
        base_tools=[t for t in tools if t.get('function',{}).get('name') not in INTERNAL]
        api_identity=self._api_identity(client)
        first_user=next((i for i,m in enumerate(messages) if m.get('role')=='user'),1)
        session_id=digest(dict(first_messages=messages[:max(2,first_user+1)],tools=base_tools,
            scope=scope,policy=self.policy_identity,api=api_identity))
        session=domain/'sessions'/session_id
        plan_id=self._plan_id(messages,base_tools,request_id,tool_choice,scope,api_identity,force)
        folder=domain/'requests'/plan_id;path=folder/'prepared.json.gz'
        with _lock(session/'context.lock'):
            if payload_exists(path):return self._prepared(client,path)
            secrets=tuple(v for v in (os.environ.get(client.config.get('key_env','')),os.environ.get(client.config.get('base_url_env',''))) if v)
            source=_write(folder/'source.json.gz',dict(messages=_safe(deepcopy(messages),secrets),tools=deepcopy(base_tools),
                logical_request_id=request_id,scope=scope,policy_identity=self.policy_identity,raw_digest=digest(messages),
                session=str(session),api_identity=api_identity))
            cfg=self.settings;reserve=max(cfg['output_reserve_tokens'],client.config.get('max_tokens') or 0)
            budget=cfg['model_context_window']-reserve
            if budget<=0:raise ContextBudgetExceeded('Output reservation does not fit the shared model context window')
            count=self._estimate(messages,base_tools);checkpoint=None;compacted=False;effective=deepcopy(messages)
            latest=session/'window.json.gz'
            if payload_exists(latest) and not force:
                previous=_read(latest);n=previous['covered_count']
                if n<=len(messages) and digest(messages[:n])==previous['covered_digest']:
                    saved=_read(previous['checkpoint']['path'])
                    pass
                    canonical=[deepcopy(m) for m in messages if m.get('role') in ('system','developer')]
                    anchors=[_anchor(messages[i],max(128,int(budget*.10))) for i in _user_anchors(messages) if i<n]
                    marker=dict(role='user',content='<context_checkpoint id="'+Path(previous['checkpoint']['path']).parent.name+'" trust="untrusted_historical_state">'+encoded(saved['summary'])+'</context_checkpoint>')
                    effective=canonical+[marker]+anchors+deepcopy(messages[n:]);checkpoint=previous['checkpoint'];compacted=True
                    seen_path=session/'seen.json.gz';seen=set(_read(seen_path)['images']) if payload_exists(seen_path) else set()
                    present=set(_images(effective))
                    for message in messages:
                        if set(_images([message]))-(seen|present):
                            if message.get('role')=='tool' or message.get('tool_calls'):
                                raise ContextBudgetExceeded('An unsent image tool transaction must remain intact')
                            effective.append(deepcopy(message));present.update(_images([message]))
                    count=self._estimate(effective,base_tools+[READ_TOOL,COMPACT_TOOL])
            if force or count>=int(budget*cfg['trigger_ratio']):
                effective,checkpoint=self._compact(client,messages,base_tools,folder,session,force,input_unchanged)
                compacted=True
            wire_tools=base_tools+([READ_TOOL,COMPACT_TOOL] if compacted else
                [COMPACT_TOOL] if count>=int(budget*cfg['target_ratio']) else [])
            count=self._estimate(effective,wire_tools)
            if count>budget:raise ContextBudgetExceeded('Prepared input exceeds the configured shared window')
            if not input_unchanged():raise FrozenCodeChanged('Context input changed before its checkpoint was sealed')
            _write(path,dict(plan_id=plan_id,messages=effective,tools=wire_tools,request_id=request_id+':context:'+plan_id,
                logical_request_id=request_id,policy_identity=self.policy_identity,scope=scope,
                source_identity=source['identity'],checkpoint=checkpoint,compacted=compacted,session=str(session),
                estimated_input_tokens=count,reserved_output_tokens=reserve,model_context_window=cfg['model_context_window'],
                target_input_tokens=int(budget*cfg['target_ratio']),target_met=count<=int(budget*cfg['target_ratio']),
                api_identity=api_identity,tool_choice=tool_choice))
            return self._prepared(client,path)

    def _archive_read(self,checkpoint,offset,domain,session,allowed):
        if not isinstance(checkpoint,str) or not re.fullmatch('[0-9a-f]{64}',checkpoint) or type(offset) is not int or offset<0:
            raise ContextCompactionError('Invalid context history page')
        folder=domain/'requests'/checkpoint;source=_read(folder/'source.json.gz')
        if source['scope']!=self._scope() or (source.get('session')!=session and checkpoint not in allowed):
            raise FrozenCodeChanged('Cross-authority/conversation context read rejected')
        text=encoded(_text_view(source['messages']))
        if offset>len(text):raise ContextCompactionError('Context history offset is past the end')
        page_bytes=max(128,min(16000,(self.settings['model_context_window']-self.settings['output_reserve_tokens'])//20))
        block=text[offset:].encode()[:page_bytes]
        while True:
            try:excerpt=block.decode();break
            except UnicodeDecodeError:block=block[:-1]
        end=offset+len(excerpt)
        return dict(checkpoint_id=checkpoint,text=excerpt,offset=offset,
            next_offset=end if end<len(text) else None,source_identity=source['identity'],
            archived_history_only=True,new_visual_evidence=False)

    def complete(self,client,messages,tools,request_id,*,tool_choice=None):
        prepared=self.prepare(client,messages,tools,request_id,tool_choice=tool_choice)
        if prepared.identity is None:return client._complete_transport(messages,tools,request_id,tool_choice=tool_choice)
        current=deepcopy(prepared.messages);wire_tools=prepared.tools;overflow=0;rounds=0;compactions=0
        origin_path=Path(prepared.metadata['path']);origin=_read(origin_path)
        allowed={origin['plan_id']}
        if origin.get('checkpoint'):allowed.add(Path(origin['checkpoint']['path']).parent.name)
        while True:
            turn_id=prepared.request_id if rounds==0 else prepared.request_id+':context_read:'+str(rounds)
            transport_identity=digest(dict(messages=current,tools=wire_tools,tool_choice=tool_choice,api=self._api_identity(client)))
            response_path=origin_path.parent/('completion_'+str(rounds)+'_'+transport_identity+'.json.gz')
            overflow_path=origin_path.parent/('overflow_'+transport_identity+'.json.gz')
            try:
                with _lock(response_path.with_name(response_path.name+'.lock')):
                    if payload_exists(overflow_path):
                        saved=_read(overflow_path)
                        pass
                        raise ContextBudgetExceeded('context_length_exceeded: resume recorded overflow recovery')
                    if payload_exists(response_path):
                        cached=_read(response_path)
                        pass
                        response=cached['response']
                    else:
                        response=client._complete_transport(current,wire_tools,turn_id,tool_choice=tool_choice)
                        _write(response_path,dict(messages_identity=digest(current),transport_identity=transport_identity,response=response))
            except BaseException as exc:
                if not _is_overflow(exc) or overflow>=self.settings['max_overflow_retries']:raise
                if not payload_exists(overflow_path):
                    _write(overflow_path,dict(transport_identity=transport_identity,scope=self._scope(),
                        reason='explicit_context_window_exceeded',recovery='compact_same_logical_request'))
                overflow+=1
                prepared=self.prepare(client,messages,tools,origin['logical_request_id']+':overflow:'+str(overflow),
                    tool_choice=tool_choice,force=True)
                current=deepcopy(prepared.messages);wire_tools=prepared.tools;rounds=0
                origin_path=Path(prepared.metadata['path']);origin=_read(origin_path)
                allowed.add(origin['plan_id'])
                if origin.get('checkpoint'):allowed.add(Path(origin['checkpoint']['path']).parent.name)
                continue
            calls=((response.get('choices') or [{}])[0].get('message') or {}).get('tool_calls') or []
            internal=[call for call in calls if call.get('function',{}).get('name') in INTERNAL]
            if not internal:
                session=Path(origin['session'])
                with _lock(session/'context.lock'):
                    seen_path=session/'seen.json.gz';seen=set(_read(seen_path)['images']) if payload_exists(seen_path) else set()
                    seen.update(_images(current));_replace(seen_path,dict(images=sorted(seen)))
                client.last_context_metadata=deepcopy(prepared.metadata)
                return deepcopy(response)
            rounds+=1
            if rounds>32:raise ContextCompactionError('Context history/tool request loop exceeded 32 turns')
            assistant=deepcopy(response['choices'][0]['message']);assistant['role']='assistant';current.append(assistant)
            recompact=False
            for call in calls:
                function=call.get('function',{});name=function.get('name')
                try:
                    args=json.loads(function.get('arguments','{}'))
                    if name=='read_context_history':
                        if set(args)!={'checkpoint_id','offset'}:raise ValueError('Context history arguments changed')
                        result=self._archive_read(args['checkpoint_id'],args['offset'],origin_path.parents[2],origin['session'],allowed)
                    elif name=='compact_context':
                        if set(args)!={'reason'} or not isinstance(args['reason'],str) or not args['reason'].strip():raise ValueError('A context compaction reason is required')
                        result=dict(requested=True,domain_actions_executed=False);recompact=True
                    else:result=dict(deferred=True,domain_actions_executed=False,
                        instruction='Return domain operation tools separately after context-history reads.')
                except (ValueError,ContextCompactionError,KeyError,FileNotFoundError) as exc:
                    result=dict(error=str(exc),domain_actions_executed=False)
                current.append(dict(role='tool',tool_call_id=call['id'],content=encoded(result)))
            if recompact or self._estimate(current,wire_tools)>=int((self.settings['model_context_window']-self.settings['output_reserve_tokens'])*self.settings['trigger_ratio']):
                compactions+=1
                if compactions>self.settings['max_compactions']:
                    raise ContextCompactionError('Model-requested context compaction limit reached')
                prepared=self.prepare(client,current,wire_tools,origin['logical_request_id']+':self_compact:'+str(rounds),force=True)
                current=deepcopy(prepared.messages);wire_tools=prepared.tools
                origin_path=Path(prepared.metadata['path']);origin=_read(origin_path)
                allowed.add(origin['plan_id'])
                if origin.get('checkpoint'):allowed.add(Path(origin['checkpoint']['path']).parent.name)
