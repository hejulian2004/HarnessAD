import os
from pathlib import Path

from harnessad.core.common import read_json

def activate(root):
    path=Path(root)/'bugfix_resume.json'
    if path.exists():
        os.environ['HARNESS_BUGFIX_RUN']=str(Path(root).resolve())

def transition():
    root=os.environ.get('HARNESS_BUGFIX_RUN')
    return read_json(Path(root)/'bugfix_resume.json') if root else None
