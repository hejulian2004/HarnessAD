from copy import deepcopy
import re

from harnessad.transport.responses import ResponsesProtocolError, _input

COMPATIBILITY_ID = 'qwen3_8_flash'
PROVIDER = 'qwen'
MODEL_IDS = ('qwen3.8-flash',)
VERIFIED = True
REASONING_EFFORTS = ('none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max')
_FUNCTION_NAME = re.compile(r'[A-Za-z0-9_-]+')

def _native_input(messages):
    items = _input(messages)
    if not items:
        raise ResponsesProtocolError('Qwen requires nonempty input')
    results = {item['call_id']: item for item in items if item['type'] == 'function_call_output'}
    ordered = []
    for item in items:
        kind = item['type']
        if kind == 'function_call_output':
            continue
        if kind == 'message':
            for part in item['content']:
                if item['role'] == 'assistant' and part['type'] == 'input_text':
                    part['type'] = 'output_text'
                if item['role'] != 'user' and part['type'] == 'input_image':
                    raise ResponsesProtocolError('Qwen image input requires a user message')
        ordered.append(item)
        if kind == 'function_call':
            ordered.append(results[item['call_id']])
    return ordered

def _function_tools(tools):
    if not isinstance(tools, list):
        raise ResponsesProtocolError('Qwen requires a registered function tool array')
    converted = []
    names = set()
    for tool in tools:
        if not isinstance(tool, dict) or tool.get('type') != 'function':
            raise ResponsesProtocolError('Qwen supports registered function tools only')
        function = tool.get('function')
        if not isinstance(function, dict) or set(function) - {'name', 'description', 'parameters', 'strict'}:
            raise ResponsesProtocolError('Invalid Qwen function tool')
        name = function.get('name')
        description = function.get('description')
        if (not isinstance(name, str) or not _FUNCTION_NAME.fullmatch(name) or name in names
                or not isinstance(description, str) or not description.strip()
                or ('parameters' in function and not isinstance(function['parameters'], dict))
                or function.get('strict', False) is not False):
            raise ResponsesProtocolError('Invalid or unsupported Qwen function definition')
        native = dict(type='function', name=name, description=description)
        if 'parameters' in function:
            native['parameters'] = deepcopy(function['parameters'])
        converted.append(native)
        names.add(name)
    return converted

def _reasoning_effort(config):
    effort, thinking = config.get('reasoning_effort'), config.get('thinking')
    if thinking is not None:
        if effort is not None:
            raise ResponsesProtocolError('Configure reasoning effort or thinking, not both')
        if not isinstance(thinking, dict) or set(thinking) != {'type'} or thinking['type'] not in ('enabled', 'disabled'):
            raise ResponsesProtocolError('Invalid Qwen thinking configuration')
        return 'xhigh' if thinking['type'] == 'enabled' else 'none'
    if effort is not None and effort not in REASONING_EFFORTS:
        raise ResponsesProtocolError('Invalid Qwen reasoning effort')
    return effort

def build_request(config, messages, tools, tool_choice=None):
    if config.get('extra_body', {}) != {}:
        raise ResponsesProtocolError('Qwen extra_body contains an unsupported or reserved parameter')
    body = dict(model=config['model'], input=_native_input(messages), stream=False)
    temperature = config.get('temperature')
    if temperature is not None:
        if type(temperature) not in (int, float) or not 0 <= temperature < 2:
            raise ResponsesProtocolError('Qwen temperature must be in [0, 2) or null')
        body['temperature'] = temperature
    maximum = config.get('max_tokens')
    if maximum is not None:
        if type(maximum) is not int or maximum < 16:
            raise ResponsesProtocolError('Qwen max_output_tokens must be an integer >= 16')
        body['max_output_tokens'] = maximum
    effort = _reasoning_effort(config)
    if effort is not None:
        body['reasoning'] = dict(effort=effort)
    converted = _function_tools(tools)
    if isinstance(tool_choice, dict):
        available = {tool['name'] for tool in converted}
        selected = tool_choice.get('tools')
        if (set(tool_choice) != {'type', 'mode', 'tools'} or tool_choice['type'] != 'allowed_tools'
                or tool_choice['mode'] not in ('auto', 'required') or not isinstance(selected, list) or not selected
                or any(not isinstance(tool, dict) or set(tool) != {'type', 'name'} or tool['type'] != 'function'
                       or not isinstance(tool['name'], str) or tool['name'] not in available for tool in selected)
                or len({tool['name'] for tool in selected}) != len(selected)):
            raise ResponsesProtocolError('Invalid Qwen allowed_tools selection')
    elif tool_choice not in (None, 'auto', 'none', 'required'):
        raise ResponsesProtocolError('Unsupported Qwen tool choice')
    if tool_choice == 'required' and len(converted) != 1:
        raise ResponsesProtocolError('Qwen required tool choice needs exactly one tool')
    if converted:
        body['tools'] = converted
        body['tool_choice'] = tool_choice or 'auto'
    elif tool_choice is not None:
        body['tool_choice'] = tool_choice
    return body
