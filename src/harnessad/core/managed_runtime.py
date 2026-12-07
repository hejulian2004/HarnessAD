from contextlib import contextmanager
from contextvars import ContextVar
import os

_ACTIVE = ContextVar('harnessad_managed_experiment', default=False)
_WORKER_FLAG = 'HARNESSAD_MANAGED_EXPERIMENT'

class PauseRequested(RuntimeError):
    pass

class Paused(RuntimeError):
    pass

class UnknownRequestOutcome(RuntimeError):
    pass

def managed():
    return _ACTIVE.get() or os.environ.get(_WORKER_FLAG) == '1'

@contextmanager
def scope():
    token = _ACTIVE.set(True)
    try:
        yield
    finally:
        _ACTIVE.reset(token)

def worker_env(env=None):
    env = dict(os.environ if env is None else env)
    if managed():
        env[_WORKER_FLAG] = '1'
    return env
