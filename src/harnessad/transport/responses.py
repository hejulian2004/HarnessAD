from copy import deepcopy

from harnessad.core.common import digest

ENDPOINT_SUFFIX='/responses'
NORMALIZED_PROTOCOL='responses_normalized_v1'
WIRE_PROTOCOL='mimo_responses_wire_v1'

def responses_base_path(path):
    return path.rstrip('/').removesuffix(ENDPOINT_SUFFIX).rstrip('/')

class ResponsesProtocolError(ValueError):pass

def _content(content,role):
    if content is None:return []
    if isinstance(content,str):return [dict(type='input_text',text=content)]
    if not isinstance(content,list):raise ResponsesProtocolError('Responses message content must be text or multimodal parts')
    result=[]
    for part in content:
        if not isinstance(part,dict):raise ResponsesProtocolError('Invalid Responses content part')
        if part.get('type')=='text' and isinstance(part.get('text'),str):
            result.append(dict(type='input_text',text=part['text']))
        elif part.get('type')=='image_url' and role!='assistant':
            image=part.get('image_url');image=dict(url=image) if isinstance(image,str) else image
            if not isinstance(image,dict) or not isinstance(image.get('url'),str):
                raise ResponsesProtocolError('Invalid registered image URL')
            result.append(dict(type='input_image',image_url=image['url'],
                **({'detail':image['detail']} if 'detail' in image else {})))
        else:raise ResponsesProtocolError('Unsupported Responses content part')
    return result

def _message_output(items,*,incomplete=False):
    texts=[];calls=[];reasoning=[]
    if not isinstance(items,list):raise ResponsesProtocolError('Responses output must be an array')
    for item in items:
        if not isinstance(item,dict):raise ResponsesProtocolError('Responses output item must be an object')
        kind=item.get('type')
        if item.get('status') not in ((None,'completed','incomplete','in_progress') if incomplete else (None,'completed')):
            raise ResponsesProtocolError('Responses output item is unfinished')
        if kind=='message':
            if item.get('role')!='assistant' or not isinstance(item.get('content'),list):
                raise ResponsesProtocolError('Invalid Responses assistant message')
            for part in item['content']:
                if not isinstance(part,dict):raise ResponsesProtocolError('Invalid Responses output content')
                if part.get('type')=='output_text' and isinstance(part.get('text'),str):texts.append(part['text'])
                elif part.get('type')=='refusal' and isinstance(part.get('refusal'),str):texts.append(part['refusal'])
                else:raise ResponsesProtocolError('Unsupported Responses output content')
        elif kind=='function_call':
            if (not isinstance(item.get('call_id'),str) or not item['call_id'] or
                    not isinstance(item.get('name'),str) or not item['name'] or
                    not isinstance(item.get('arguments'),str)):
                raise ResponsesProtocolError('Invalid Responses function call')
            calls.append(dict(id=item['call_id'],type='function',function=dict(name=item['name'],arguments=item['arguments'])))
        elif kind=='reasoning':
            for part in [*item.get('content',[]),*item.get('summary',[])]:
                if isinstance(part,dict) and isinstance(part.get('text'),str):reasoning.append(part['text'])
        else:raise ResponsesProtocolError('Unregistered Responses output item type')
    if len({call['id'] for call in calls})!=len(calls):raise ResponsesProtocolError('Duplicate Responses function call ID')
    message=dict(role='assistant',content=''.join(texts) if texts else None,responses_output=deepcopy(items))
    if calls:message['tool_calls']=calls
    if reasoning:message['reasoning_content']=''.join(reasoning)
    return message

def _input(messages):
    if not isinstance(messages,list):raise ResponsesProtocolError('Responses input requires an ordered message array')
    result=[];pending=set();seen=set()
    for message in messages:
        if not isinstance(message,dict):raise ResponsesProtocolError('Invalid Responses history message')
        role=message.get('role')
        if role=='tool':
            key=message.get('tool_call_id')
            if not isinstance(key,str) or key not in pending:raise ResponsesProtocolError('Responses tool output has no matching call ID')
            content=message.get('content')
            if not isinstance(content,str):raise ResponsesProtocolError('Responses tool output must retain its exact serialized text')
            result.append(dict(type='function_call_output',call_id=key,output=content));pending.remove(key)
            continue
        if role not in ('system','developer','user','assistant'):raise ResponsesProtocolError('Unsupported Responses message role')
        if role=='assistant' and 'responses_output' in message:
            items=message['responses_output'];projected=_message_output(items)
            if (message.get('content')!=projected.get('content') or
                    message.get('tool_calls',[])!=projected.get('tool_calls',[]) or
                    message.get('reasoning_content')!=projected.get('reasoning_content')):
                raise ResponsesProtocolError('Normalized assistant history differs from its native Responses output')
            result.extend(deepcopy(items))
            calls=projected.get('tool_calls',[])
        else:
            if message.get('reasoning_content'):
                raise ResponsesProtocolError('Historical Chat reasoning requires an explicit Responses migration proof')
            content=_content(message.get('content'),role)
            if content:result.append(dict(type='message',role=role,content=content))
            calls=message.get('tool_calls',[]) if role=='assistant' else []
            for call in calls:
                function=call.get('function',{})
                if (call.get('type')!='function' or not isinstance(call.get('id'),str) or not call['id'] or
                        not isinstance(function.get('name'),str) or not isinstance(function.get('arguments'),str)):
                    raise ResponsesProtocolError('Invalid assistant function call history')
                result.append(dict(type='function_call',call_id=call['id'],name=function['name'],arguments=function['arguments']))
        for call in calls:
            key=call['id']
            if key in seen:raise ResponsesProtocolError('Duplicate Responses history call ID')
            seen.add(key);pending.add(key)
    if pending:raise ResponsesProtocolError('Responses history contains an unanswered function call')
    return result

def build_request(config,messages,tools,tool_choice=None):
    from harnessad.transport.model_compat import resolve
    return resolve(config).build_request(config,messages,tools,tool_choice)

def normalize_response(native):
    if (not isinstance(native,dict) or native.get('object')!='response' or
            not isinstance(native.get('id'),str) or not native['id'] or not isinstance(native.get('output'),list)):
        raise ResponsesProtocolError('Current transport requires a native Responses object')
    if native.get('error'):raise ResponsesProtocolError('Responses returned an explicit provider error')
    status=native.get('status')
    if status not in ('completed','incomplete'):raise ResponsesProtocolError('Responses has no terminal completion status')
    message=_message_output(native['output'],incomplete=status=='incomplete');finish='tool_calls' if message.get('tool_calls') else 'stop'
    if status=='incomplete':
        reason=(native.get('incomplete_details') or {}).get('reason')
        if reason not in ('max_output_tokens','content_filter'):raise ResponsesProtocolError('Unknown incomplete Responses reason')
        finish='length' if reason=='max_output_tokens' else 'content_filter'
    result=dict(protocol=NORMALIZED_PROTOCOL,object='harness.responses.normalized',id=native['id'],
        choices=[dict(index=0,message=message,finish_reason=finish)],native_response=deepcopy(native),
        native_response_sha256=digest(native))
    for source,target in (('model','model'),('created_at','created')):
        if source in native:result[target]=deepcopy(native[source])
    usage=native.get('usage')
    if usage is not None:
        if not isinstance(usage,dict):raise ResponsesProtocolError('Invalid native Responses usage')
        mapped={}
        for source,target in (('input_tokens','prompt_tokens'),('output_tokens','completion_tokens'),
                ('total_tokens','total_tokens'),('input_tokens_details','prompt_tokens_details'),
                ('output_tokens_details','completion_tokens_details')):
            if source in usage:mapped[target]=deepcopy(usage[source])
        result['usage']=mapped
    return result

def verify_normalized(value):
    if (not isinstance(value, dict) or value.get('protocol') != NORMALIZED_PROTOCOL or normalize_response(value.get('native_response')) != value):
        raise ResponsesProtocolError('Normalized Responses receipt differs from its native response')
    return value

def legacy_chat_wire(config,messages,tools,tool_choice=None,*,stream=False):
    body=dict(model=config['model'],messages=deepcopy(messages),temperature=config['temperature'],stream=False,
        **deepcopy(config.get('extra_body',{})))
    if config.get('max_tokens') is not None:body['max_tokens']=config['max_tokens']
    else:body.pop('max_tokens',None);body.pop('max_completion_tokens',None)
    body.update(messages=deepcopy(messages),model=config['model'])
    for key in ('reasoning_effort','thinking'):
        if config.get(key) is not None:body[key]=deepcopy(config[key])
    if tools:body.update(tools=deepcopy(tools),tool_choice=tool_choice or 'auto',parallel_tool_calls=False)
    elif tool_choice is not None:
        for key in ('tools','tool_choice','parallel_tool_calls'):body.pop(key,None)
    if stream:body.update(stream=True,stream_options={**body.get('stream_options',{}),'include_usage':True})
    return body
