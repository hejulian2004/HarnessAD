from copy import deepcopy

from harnessad.transport.responses import ResponsesProtocolError, _input

COMPATIBILITY_ID='mimo_v2_6_flash'
PROVIDER='mimo'
MODEL_IDS=('mimo-v2.6-flash',)
VERIFIED=True
REASONING_EFFORTS=frozenset(('none','minimal','low','medium','high','xhigh','max','ultra'))

def build_request(config,messages,tools,tool_choice=None):
    extra=deepcopy(config.get('extra_body',{}))
    if not isinstance(extra,dict):raise ResponsesProtocolError('extra_body must be an object')
    reserved={'model','input','messages','instructions','tools','tool_choice','parallel_tool_calls','stream','stream_options',
        'max_tokens','max_completion_tokens','max_output_tokens','reasoning_effort','thinking','reasoning',
        'background','previous_response_id','context_management'}
    if reserved&set(extra):raise ResponsesProtocolError('extra_body contains a reserved or unsupported Responses parameter')
    body=dict(extra,model=config['model'],input=_input(messages),stream=False)
    if 'temperature' in config:body['temperature']=config['temperature']
    maximum=config.get('max_tokens')
    if maximum is not None:
        if type(maximum) is not int or not 1<=maximum<=131072:raise ResponsesProtocolError('MiMo output limit must be in [1, 131072] or null')
        body['max_output_tokens']=maximum
    effort=config.get('reasoning_effort');thinking=config.get('thinking')
    if effort is not None and thinking is not None:raise ResponsesProtocolError('Configure reasoning effort or thinking, not both')
    if thinking is not None:
        if not isinstance(thinking,dict) or set(thinking)!={'type'} or thinking['type'] not in ('enabled','disabled'):
            raise ResponsesProtocolError('Invalid Responses thinking configuration')
        effort='none' if thinking['type']=='disabled' else 'medium'
    if effort is not None:
        if effort not in REASONING_EFFORTS:raise ResponsesProtocolError('Invalid Responses reasoning effort')
        body['reasoning']=dict(effort=effort)
    if tool_choice not in (None,'auto'):raise ResponsesProtocolError('MiMo Responses supports only auto tool choice')
    if tools:
        converted=[]
        for tool in tools:
            if not isinstance(tool,dict) or tool.get('type')!='function' or not isinstance(tool.get('function'),dict):
                raise ResponsesProtocolError('Responses requires registered function tools')
            function=tool['function']
            converted.append(dict(type='function',name=function['name'],parameters=deepcopy(function['parameters']),
                strict=function.get('strict',False),**({'description':function['description']} if 'description' in function else {})))
        body.update(tools=converted,tool_choice='auto')
    return body

