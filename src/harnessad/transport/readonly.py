from copy import deepcopy
import os
from urllib.parse import urlsplit
from harnessad.core.common import digest
from harnessad.transport.responses import responses_base_path

PROTOCOL = 'isolated_inspection_requests_v1'

def endpoint_identity(config):
    raw = os.environ.get(config.get('base_url_env', ''), '')
    try:
        parsed = urlsplit(raw)
        port = parsed.port
        path = responses_base_path(parsed.path)
    except (TypeError,ValueError):
        raise ValueError('API endpoint identity is invalid') from None
    return digest(dict(scheme=parsed.scheme, host=parsed.hostname, port=port, path=path))

def request_body(config, messages, tools, tool_choice=None):
    from harnessad.transport.responses import build_request
    return build_request(config, messages, tools, tool_choice)

def output_reservation_tokens(config):
    value=config.get('max_tokens')
    if value is None:value=config.get('reservation_output_tokens')
    if type(value) is not int or value<1:
        raise ValueError('Priced calls with provider-default output need reservation_output_tokens')
    return value

def call_identity(client, messages, tools, request_id, tool_choice=None, protocol=PROTOCOL):
    from harnessad.transport.response_policy import response_policy_identity
    cfg = getattr(client, 'config', {})
    body = request_body(cfg, messages, tools, tool_choice) if 'model' in cfg else dict(
        messages=messages, tools=tools, tool_choice=tool_choice)
    binding=dict(request=body, endpoint=endpoint_identity(cfg), protocol=protocol, logical_task=request_id)
    if response_policy_identity() is not None:binding['response_policy']=response_policy_identity()
    return digest(binding)

def context_check(client, messages, tools):
    cfg = getattr(client, 'config', {})
    counter = getattr(client, 'count_context_tokens', None)
    limit = cfg.get('confirmed_context_limit')
    count = counter(messages, tools) if callable(counter) else None
    output=cfg.get('max_tokens')
    if count is not None and limit is not None and output is not None and count + output > limit:
        raise ValueError('Confirmed context limit exceeded; automatic truncation is disabled')
    return dict(status='known' if count is not None and limit and output is not None else 'unknown', input_tokens=count, limit=limit)

def readonly_rejected(exc):
    text = str(exc).lower()
    return ('http 400' in text or 'http 422' in text) and any(
        term in text for term in ('tool_choice', 'parallel_tool_calls')) and any(
        term in text for term in ('unsupported', 'not supported', 'not allowed', 'invalid'))
