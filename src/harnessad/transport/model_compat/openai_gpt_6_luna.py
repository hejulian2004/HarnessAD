from copy import deepcopy
import math

from harnessad.transport.responses import ResponsesProtocolError, _input

COMPATIBILITY_ID = 'openai_gpt_6_luna'
PROVIDER = 'openai'
MODEL_IDS = ('gpt-6-luna',)
VERIFIED = True
REASONING_EFFORTS = frozenset(('none', 'low', 'medium', 'high', 'xhigh', 'max'))
MAX_OUTPUT_TOKENS = 128000

def _function_tools(tools):
    converted = []
    names = set()
    for tool in tools:
        if not isinstance(tool, dict) or tool.get('type') != 'function':
            raise ResponsesProtocolError('GPT-6 Luna requires registered function tools')
        function = tool.get('function')
        if not isinstance(function, dict) or set(function) - {'name', 'description', 'parameters', 'strict'}:
            raise ResponsesProtocolError('Invalid GPT-6 Luna function tool')
        name = function.get('name')
        strict = function.get('strict', False)
        if (not isinstance(name, str) or not name or name in names
                or not isinstance(function.get('parameters'), dict) or type(strict) is not bool):
            raise ResponsesProtocolError('Invalid GPT-6 Luna function tool name or schema')
        names.add(name)
        converted.append(dict(type='function', **{**deepcopy(function), 'strict': strict}))
    return converted, names

def build_request(config, messages, tools, tool_choice=None):
    if config.get('extra_body', {}) != {} or config.get('thinking') is not None:
        raise ResponsesProtocolError('GPT-6 Luna uses native reasoning effort and the registered Responses fields')
    inputs = _input(messages)
    if not inputs:
        raise ResponsesProtocolError('GPT-6 Luna requires nonempty input')
    for item in inputs:
        if item['type'] == 'message' and item['role'] == 'assistant':
            parts = item['content']
            if parts and all(part['type'] == 'input_text' for part in parts):
                item['content'] = ''.join(part['text'] for part in parts)
    body = dict(model=config['model'], input=inputs, store=False, stream=False)

    effort = config.get('reasoning_effort')
    if effort is not None:
        if not isinstance(effort, str) or effort not in REASONING_EFFORTS:
            raise ResponsesProtocolError('Unsupported GPT-6 Luna reasoning effort')
        body['reasoning'] = dict(effort=effort)
    temperature = config.get('temperature')
    if temperature is not None:
        if effort != 'none' or type(temperature) not in (int, float) or not math.isfinite(temperature) or not 0 <= temperature <= 2:
            raise ResponsesProtocolError('GPT-6 Luna temperature requires reasoning effort none and a value in [0, 2]')
        body['temperature'] = temperature
    maximum = config.get('max_tokens')
    if maximum is not None:
        if type(maximum) is not int or not 16 <= maximum <= MAX_OUTPUT_TOKENS:
            raise ResponsesProtocolError('GPT-6 Luna output limit must be in [16, 128000] or null')
        body['max_output_tokens'] = maximum

    converted, names = _function_tools(tools)
    if isinstance(tool_choice, dict):
        name = tool_choice.get('name')
        if (set(tool_choice) != {'type', 'name'} or tool_choice.get('type') != 'function'
                or not isinstance(name, str) or name not in names):
            raise ResponsesProtocolError('GPT-6 Luna tool choice must name a registered function')
    elif tool_choice not in (None, 'auto', 'none', 'required'):
        raise ResponsesProtocolError('Unsupported GPT-6 Luna tool choice')
    if tool_choice == 'required' and not converted:
        raise ResponsesProtocolError('GPT-6 Luna required tool choice needs a registered function')
    if converted:
        body['tools'] = converted
        body['tool_choice'] = deepcopy(tool_choice) if tool_choice is not None else 'auto'
    elif tool_choice is not None:
        body['tool_choice'] = tool_choice
    return body
