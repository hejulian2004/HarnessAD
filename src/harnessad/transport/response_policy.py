from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy

EVOLUTION_DECISION_POLICY = dict(protocol='evolution_decision_output_v1',
    tool_arguments_utf8_bytes=32768)
_POLICY = ContextVar('harness_response_policy', default=None)

def response_policy_identity():
    return deepcopy(_POLICY.get())

@contextmanager
def response_policy(policy):
    if policy is not None and (not isinstance(policy, dict) or
            set(policy) != {'protocol', 'tool_arguments_utf8_bytes'} or
            policy.get('protocol') != EVOLUTION_DECISION_POLICY['protocol'] or
            type(policy.get('tool_arguments_utf8_bytes')) is not int or
            policy['tool_arguments_utf8_bytes'] < 1):
        raise ValueError('Invalid request response policy')
    token = _POLICY.set(deepcopy(policy))
    try:
        yield
    finally:
        _POLICY.reset(token)
