from pathlib import Path

from harnessad.core.common import FrozenCodeChanged
from harnessad.layout import PACKAGE_ROOT

PROMPT_ROOT = PACKAGE_ROOT/'prompt'

def load_prompt(name):
    relative = Path(name)
    path = PROMPT_ROOT/relative
    if (relative.is_absolute() or not relative.parts or '..' in relative.parts or relative.suffix!='.txt' or
            path.resolve()!=path):
        raise FrozenCodeChanged('System prompt requires a canonical relative template path: '+str(name))
    try:
        value = path.read_bytes().decode('utf-8')
    except (OSError, UnicodeError) as exc:
        raise FrozenCodeChanged('System prompt cannot be read: '+str(name)) from exc
    if not value.strip() or value.startswith('\ufeff'):
        raise FrozenCodeChanged('System prompt is empty or has a noncanonical encoding: '+str(name))
    return value
