from pathlib import Path
import os
import sys

PACKAGE_ROOT=Path(__file__).resolve().parent
REPOSITORY_ROOT=PACKAGE_ROOT.parent

def module_command(name, *arguments, python=None):
    if name == 'harnessad':
        return [str(python or sys.executable), str(PACKAGE_ROOT/'run.py'), *map(str, arguments)]
    if not name.startswith('harnessad.'):
        raise ValueError('Only isolated package modules can be launched')
    return [str(python or sys.executable), str(PACKAGE_ROOT/'run.py'), '--module', name, *map(str, arguments)]

def module_file(name):
    if not name.startswith('harnessad.'):raise ValueError('Only Harness modules have owned source paths')
    path=PACKAGE_ROOT.joinpath(*name.split('.')[1:]).with_suffix('.py')
    if not path.is_file():raise FileNotFoundError(path)
    return path

def package_sources():
    paths=[]
    excluded={'references','tests','__pycache__','.venv','.verification','.git'}
    for directory,children,files in os.walk(PACKAGE_ROOT):
        children[:]=[name for name in children if name not in excluded]
        paths.extend(Path(directory)/name for name in files if name.endswith('.py'))
    return sorted(paths)

def prompt_sources():
    root = PACKAGE_ROOT/'prompt'
    seed = root/'detection/seed'
    sources = [*root.rglob('*.txt'), *(seed/name for name in ('system.md', 'evolve.md', 'skills.json'))]
    if root.resolve()!=root or any(path.resolve()!=path or not path.is_file() for path in sources):
        raise ValueError('Frozen prompt source is missing or noncanonical')
    return sorted(sources)

def archived_module_file(package_root, name):
    if not name.startswith('harnessad.'):
        raise ValueError('Only canonical package modules may be archived')
    path=Path(package_root).joinpath(*name.split('.')[1:]).with_suffix('.py')
    if not path.is_file():raise FileNotFoundError(name)
    return path
