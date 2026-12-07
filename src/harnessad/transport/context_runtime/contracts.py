import json
import math
import re

from harnessad.core.common import HARNESS_ROOT, FrozenCodeChanged, encoded, read_json
from harnessad.core.prompt_templates import load_prompt

PROTOCOL='shared_codex_context_v1'
DEFAULT_WINDOW=256000
SUMMARY_FIELDS={'summary','constraints','decisions','pending','evidence_refs','uncertainties'}
SUMMARY_PROMPT=load_prompt('context/summary.txt')
READ_TOOL=dict(type='function',function=dict(name='read_context_history',
    description='Read archived text from this agent context checkpoint only; images are references, not new visual evidence.',
    parameters=dict(type='object',properties=dict(checkpoint_id=dict(type='string'),offset=dict(type='integer',minimum=0)),
        required=['checkpoint_id','offset'],additionalProperties=False)))
COMPACT_TOOL=dict(type='function',function=dict(name='compact_context',
    description='Request a fresh continuation checkpoint of this same conversation; does not execute domain actions.',
    parameters=dict(type='object',properties=dict(reason=dict(type='string',minLength=1,maxLength=2000)),required=['reason'],additionalProperties=False)))
INTERNAL={'read_context_history','compact_context'}

class ContextBudgetExceeded(RuntimeError):pass
class ContextCompactionError(RuntimeError):pass

def _default_window(config):
    model = str((config.get('api') or {}).get('model') or '').strip().casefold()
    if any(tag in model for tag in ('qwen', 'luna')):
        return 128000
    return DEFAULT_WINDOW

def settings(config):
    raw=(config['context_management'] if 'context_management' in config else
        read_json(HARNESS_ROOT/'configs/context.json'))
    if not isinstance(raw,dict):raise ValueError('context_management must be an object')
    keys={'enabled','model_context_window','trigger_ratio','target_ratio','output_reserve_tokens',
        'summary_tokens','retain_recent_groups','max_compactions','max_overflow_retries','max_summary_calls'}
    if set(raw)-keys:raise ValueError('Unknown shared context setting: '+','.join(sorted(set(raw)-keys)))
    window=raw.get('model_context_window',_default_window(config))
    if type(window) is not int or window<512:raise ValueError('Shared context window must be an integer >=512')
    value=dict(enabled=True,model_context_window=window,trigger_ratio=.8,target_ratio=.5,
        output_reserve_tokens=min(32768,max(64,window//8)),summary_tokens=min(4096,max(64,window//32)),
        retain_recent_groups=2,max_compactions=4,max_overflow_retries=2,max_summary_calls=64)
    value.update(raw)
    if type(value['enabled']) is not bool:raise ValueError('Context enabled must be boolean')
    if any(type(value[k]) not in (float,int) or not math.isfinite(value[k]) for k in ('trigger_ratio','target_ratio')):
        raise ValueError('Context ratios must be finite numbers')
    if not 0<value['target_ratio']<value['trigger_ratio']<1:raise ValueError('Context target must be below trigger below one')
    for key in ('output_reserve_tokens','summary_tokens','retain_recent_groups','max_compactions','max_overflow_retries','max_summary_calls'):
        if type(value[key]) is not int or value[key]<1:raise ValueError('Invalid shared context positive integer: '+key)
    if value['output_reserve_tokens']>=window or value['summary_tokens']>=window:
        raise ValueError('Context output/summary reserve must fit the shared window')
    return value

def _summary_text(message):
    text = message.get('content')
    if not isinstance(text, str):
        raise ContextCompactionError('Context summary must be structured JSON')
    text = text.strip()
    if text.startswith('```'):
        _, newline, body = text.partition('\n')
        if not newline or not body.endswith('```'):
            raise ContextCompactionError('Context summary must be structured JSON')
        text = body[:-3].strip()
    return text

def _unique_fields(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError('Duplicate JSON field in context summary')
    return value

def _summary_value(value):
    if (not isinstance(value,dict) or set(value)!=SUMMARY_FIELDS or not isinstance(value['summary'],str) or not value['summary'].strip() or
        any(not isinstance(value[k],list) or any(not isinstance(x,str) for x in value[k]) for k in SUMMARY_FIELDS-{'summary'})):
        raise ContextCompactionError('Context summary schema changed')
    return value

def _validate_summary(response):
    choices = response.get('choices') if isinstance(response, dict) else None
    choice = choices[0] if isinstance(choices, list) and choices else None
    message = choice.get('message') if isinstance(choice, dict) else None
    if not isinstance(message, dict):
        raise ContextCompactionError('Context summary must be structured JSON')
    if choice.get('finish_reason') == 'length' or message.get('tool_calls'):
        raise ContextCompactionError('Invalid truncated/tool-using context summary')
    text = _summary_text(message)
    try:
        value = json.loads(text, object_pairs_hook=_unique_fields)
    except ValueError:
        raise ContextCompactionError('Context summary must be structured JSON') from None
    return _summary_value(value)

def _repair_duplicate_summary_array(response) -> dict | None:
    choices = response.get('choices') if isinstance(response, dict) else None
    if not isinstance(choices, list) or len(choices) != 1:
        return None
    choice = choices[0]
    if not isinstance(choice, dict) or choice.get('finish_reason') != 'stop':
        return None
    message = choice.get('message')
    if not isinstance(message, dict) or message.get('tool_calls'):
        return None

    try:
        text = _summary_text(message)
        json.loads(text, object_pairs_hook=_unique_fields)
    except json.JSONDecodeError as error:
        if error.msg != "Expecting ',' delimiter":
            return None
        colon = error.pos
    except (ContextCompactionError, ValueError):
        return None
    else:
        return None

    repeated = re.search(r',\s*(?P<key>"[a-z_]+")\s*\Z', text[:colon])
    opener = re.match(r':\s*\[', text[colon:])
    if repeated is None or opener is None:
        return None
    field = repeated['key'][1:-1]
    if field not in SUMMARY_FIELDS - {'summary'}:
        return None

    try:
        prefix = json.loads(text[:repeated.start()] + ']}', object_pairs_hook=_unique_fields)
        if (not isinstance(prefix, dict) or next(reversed(prefix), None) != field
                or not isinstance(prefix[field], list) or any(not isinstance(value, str) for value in prefix[field])):
            return None
        repaired = text[:repeated.start('key')] + text[colon + opener.end():]
        return _summary_value(json.loads(repaired, object_pairs_hook=_unique_fields))
    except (ContextCompactionError, ValueError):
        return None

def _is_overflow(exc):
    if isinstance(exc,FrozenCodeChanged):return False
    text=str(exc).lower();details=getattr(exc,'details',None)
    if details is not None:text+=' '+encoded(details).lower()
    return any(term in text for term in ('context_length_exceeded','context_window_exceeded','maximum context length',
        'maximum context window','exceeds the context window','too many input tokens'))
