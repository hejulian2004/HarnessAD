from copy import deepcopy
import math
import re
from urllib.parse import urlsplit

from harnessad.transport.responses import ResponsesProtocolError, _input

COMPATIBILITY_ID = 'deepseek4_1_flash'
PROVIDER = 'deepseek'
MODEL_IDS = ('deepseek-v4.1-flash', 'deepseek-flash')
VERIFIED = True
MAX_OUTPUT_TOKENS = 393216
REASONING_EFFORTS = frozenset(('none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max', 'ultra'))
_FUNCTION_NAME = re.compile(r'[a-zA-Z0-9_-]{1,128}')

def _text_options(extra):
    if not isinstance(extra, dict) or set(extra) - {'text'}:
        raise ResponsesProtocolError('DeepSeek extra_body contains an unsupported or reserved parameter')
    if 'text' not in extra:
        return {}
    text = extra['text']
    if not isinstance(text, dict) or set(text) != {'format'} or not isinstance(text['format'], dict):
        raise ResponsesProtocolError('DeepSeek text requires only a native format object')
    form = text['format']
    kind = form.get('type')
    if kind in ('text', 'json_object'):
        valid = set(form) == {'type'}
    elif kind == 'json_schema':
        valid = (set(form) == {'type', 'name', 'schema'} and isinstance(form['name'], str)
            and bool(form['name']) and isinstance(form['schema'], dict))
    else:
        valid = False
    if not valid:
        raise ResponsesProtocolError('Invalid or unverified DeepSeek text format')
    return deepcopy(extra)

def _validate_image(part, role):
    if role not in ('user', 'developer'):
        raise ResponsesProtocolError('DeepSeek images require a user or developer message')
    if part.get('detail', 'auto') not in ('low', 'high', 'original', 'auto'):
        raise ResponsesProtocolError('Invalid DeepSeek image detail')
    url = part.get('image_url')
    if not isinstance(url, str):
        raise ResponsesProtocolError('DeepSeek requires a registered image URL')
    if url.startswith('data:'):
        if not any(url.startswith('data:image/' + kind + ';base64,') for kind in ('png', 'jpeg', 'gif', 'webp')):
            raise ResponsesProtocolError('Unsupported DeepSeek inline image format')
    else:
        parsed = urlsplit(url)
        if parsed.scheme not in ('http', 'https') or not parsed.hostname or len(url) > 8192:
            raise ResponsesProtocolError('Invalid DeepSeek image URL')

def _native_input(messages):
    items = _input(messages)
    if not items:
        raise ResponsesProtocolError('DeepSeek requires nonempty input')
    for item in items:
        kind = item['type']
        if kind == 'reasoning':
            if item.get('summary'):
                raise ResponsesProtocolError('DeepSeek requires plaintext reasoning content, not summaries')
            content = item.get('content')
            if not isinstance(content, list) or any(not isinstance(part, dict)
                    or part.get('type') != 'reasoning_text' or not isinstance(part.get('text'), str) for part in content):
                raise ResponsesProtocolError('Invalid DeepSeek plaintext reasoning item')
            if item.get('encrypted_content') is not None and not any(part['text'] for part in content):
                raise ResponsesProtocolError('DeepSeek encrypted-only reasoning has no supported plaintext continuation')
        elif kind == 'message':
            for part in item['content']:
                if part.get('type') == 'input_image':
                    _validate_image(part, item['role'])
                elif part.get('type') not in ('input_text', 'output_text'):
                    raise ResponsesProtocolError('Unsupported DeepSeek history content')
        elif kind not in ('function_call', 'function_call_output'):
            raise ResponsesProtocolError('Unsupported DeepSeek history item')
    return items

def _function_tools(tools):
    if not isinstance(tools, list):
        raise ResponsesProtocolError('DeepSeek requires a registered function tool array')
    converted = []
    names = set()
    for tool in tools:
        if not isinstance(tool, dict) or set(tool) != {'type', 'function'} or tool['type'] != 'function':
            raise ResponsesProtocolError('DeepSeek supports registered function tools only')
        function = tool['function']
        if (not isinstance(function, dict) or set(function) - {'name', 'description', 'parameters', 'strict'}
                or not isinstance(function.get('name'), str) or not _FUNCTION_NAME.fullmatch(function['name'])
                or function['name'] in names or not isinstance(function.get('parameters'), dict)
                or ('description' in function and not isinstance(function['description'], str))):
            raise ResponsesProtocolError('Invalid DeepSeek function tool')
        if 'strict' in function and function['strict'] is not False:
            raise ResponsesProtocolError('DeepSeek strict function enforcement requires a separately verified Beta contract')
        names.add(function['name'])
        converted.append(dict(type='function', **deepcopy(function)))
    return converted, names

def build_request(config, messages, tools, tool_choice=None):
    body = dict(_text_options(config.get('extra_body', {})), model=config['model'],
        input=_native_input(messages), stream=False)
    if config.get('temperature') is not None:
        value = config['temperature']
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 2):
            raise ResponsesProtocolError('DeepSeek temperature must be null or in [0, 2]')
        body['temperature'] = value
    maximum = config.get('max_tokens')
    if maximum is not None:
        if type(maximum) is not int or not 1 <= maximum <= MAX_OUTPUT_TOKENS:
            raise ResponsesProtocolError('DeepSeek output limit must be in [1, 393216] or null')
        body['max_output_tokens'] = maximum
    effort, thinking = config.get('reasoning_effort'), config.get('thinking')
    if effort is not None and thinking is not None:
        raise ResponsesProtocolError('Configure reasoning effort or thinking, not both')
    if thinking is not None:
        if not isinstance(thinking, dict) or set(thinking) != {'type'} or thinking['type'] not in ('enabled', 'disabled'):
            raise ResponsesProtocolError('Invalid DeepSeek thinking configuration')
        effort = 'none' if thinking['type'] == 'disabled' else 'high'
    if effort is not None:
        if not isinstance(effort, str) or effort not in REASONING_EFFORTS:
            raise ResponsesProtocolError('Invalid DeepSeek reasoning effort')
        body['reasoning'] = dict(effort=effort)
    converted, names = _function_tools(tools)
    if isinstance(tool_choice, dict):
        if set(tool_choice) != {'type', 'name'} or tool_choice.get('type') != 'function' or tool_choice.get('name') not in names:
            raise ResponsesProtocolError('DeepSeek tool choice must name a registered native function')
    elif tool_choice not in (None, 'none', 'auto', 'required'):
        raise ResponsesProtocolError('Unsupported DeepSeek tool choice')
    if tool_choice == 'required' and not converted:
        raise ResponsesProtocolError('DeepSeek required tool choice needs a registered tool')
    if converted:
        body['tools'] = converted
        body['tool_choice'] = deepcopy(tool_choice) if tool_choice is not None else 'auto'
    elif tool_choice is not None:
        body['tool_choice'] = deepcopy(tool_choice)
    return body
