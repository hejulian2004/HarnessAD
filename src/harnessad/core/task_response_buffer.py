from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import os
from pathlib import Path
import tempfile
from threading import BoundedSemaphore, RLock

from harnessad.core.common import FrozenCodeChanged

_ACTIVE = ContextVar("harnessad_task_response_buffer", default=None)
_WRITERS = BoundedSemaphore(2)

class ResponseBufferError(FrozenCodeChanged):
    pass

class TaskResponseBuffer:
    def __init__(self):
        self._files = {}
        self._commits = {}
        self._lock = RLock()

    def stage(self, path, value, *, replace=False):
        path = Path(path).resolve()
        with self._lock:
            previous = self._files.get(path)
            if previous is not None and not replace and previous[0] != value:
                raise ResponseBufferError("The task produced two different payloads for one receipt")
            self._files[path] = (bytes(value), replace)

    def read(self, path):
        with self._lock:
            entry = self._files.get(Path(path).resolve())
            return None if entry is None else entry[0]

    def after_files(self, key, commit):
        with self._lock:
            self._commits[key] = commit

    def flush(self):
        with _WRITERS, self._lock:
            touched = set()
            try:
                for path, (value, replace) in self._files.items():
                    _commit_payload(path, value, replace)
                    touched.add(path.parent)
                for folder in sorted(touched):
                    descriptor = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
                    try:
                        os.fsync(descriptor)
                    finally:
                        os.close(descriptor)
                for key in tuple(self._commits):
                    self._commits[key]()
                    del self._commits[key]
            except OSError as error:
                raise ResponseBufferError(f"Cannot commit task responses: {error.__class__.__name__}") from error
            self._files.clear()

def _commit_payload(path, value, replace):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if path.exists() and not replace:
        if path.read_bytes() != value:
            raise ResponseBufferError("A committed response conflicts with the task payload")
        return
    descriptor, name = tempfile.mkstemp(prefix=".response-staging-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        if replace:
            os.replace(name, path)
        else:
            try:
                os.link(name, path)
            except FileExistsError:
                if path.read_bytes() != value:
                    raise ResponseBufferError("Another writer committed a different response") from None
    finally:
        Path(name).unlink(missing_ok=True)

def buffering():
    return _ACTIVE.get() is not None

def active_response_buffer():
    return _ACTIVE.get()

def defer_response_commit(key, commit):
    active = _ACTIVE.get()
    if active is None:
        return False
    active.after_files(key, commit)
    return True

def stage_bytes(path, value, *, replace=False):
    active = _ACTIVE.get()
    if active is None:
        return False
    active.stage(path, value, replace=replace)
    return True

def read_bytes(path):
    active = _ACTIVE.get()
    value = active.read(path) if active is not None else None
    return Path(path).read_bytes() if value is None else value

def payload_exists(path):
    active = _ACTIVE.get()
    return (active is not None and active.read(path) is not None) or Path(path).is_file()

def payload_sha(path):
    return hashlib.sha256(read_bytes(path)).hexdigest()

def flush_response_task():
    active = _ACTIVE.get()
    if active is not None:
        active.flush()

@contextmanager
def response_task():
    if buffering():
        yield
        return
    active = TaskResponseBuffer()
    token = _ACTIVE.set(active)
    try:
        yield
    finally:
        try:
            active.flush()
        finally:
            _ACTIVE.reset(token)
