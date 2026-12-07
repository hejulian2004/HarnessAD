import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading

HARNESS_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path.cwd().resolve()
_SOURCE_FILES = {}
_SOURCE_LOCK = threading.RLock()

class FrozenCodeChanged(RuntimeError):
    pass

def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)

def digest(value):
    return hashlib.sha256(encoded(value).encode()).hexdigest()

def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()

def read_json(path):
    with Path(path).open() as stream:
        return json.load(stream)

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix='.staging-')
    try:
        with os.fdopen(fd, 'w') as stream:
            stream.write(encoded(value) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if Path(temporary).exists():
            Path(temporary).unlink()

def immutable_json(path, value):
    path = Path(path)
    if path.exists():
        from harnessad.core.managed_runtime import managed

        if not managed() and read_json(path) != value:
            raise FrozenCodeChanged(f'Immutable record changed: {path.name}')
    else:
        write_json(path, value)

def source_identity():
    from harnessad.core.managed_runtime import managed
    from harnessad.layout import package_sources, prompt_sources
    if managed():
        return 'managed-experiment'
    base = HARNESS_ROOT
    values={}
    with _SOURCE_LOCK:
        for path in (*package_sources(), *prompt_sources()):
            stat=path.stat();signature=(stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns)
            cached=_SOURCE_FILES.get(str(path))
            if cached is None or cached[0]!=signature:
                checksum=sha(path);after=path.stat()
                if signature!=(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns):
                    raise FrozenCodeChanged('Source changed while capturing its execution identity')
                _SOURCE_FILES[str(path)]=(signature,checksum)
            values[str(path.relative_to(base))]=_SOURCE_FILES[str(path)][1]
        return digest(values)

def resolve(path):
    path = Path(path)
    return path.resolve() if path.is_absolute() else (Path.cwd().resolve() / path).resolve()

def executable_path(path):
    path=Path(path)
    return Path(os.path.abspath(path if path.is_absolute() else Path.cwd().resolve()/path))

def contained(base, relative):
    base = Path(base).resolve()
    path = (base / relative).resolve()
    if not path.is_relative_to(base):
        raise ValueError('Path escapes workspace')
    return path
