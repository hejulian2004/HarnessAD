from collections import Counter, OrderedDict
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import stat
import threading
import time
import weakref

from harnessad.core.common import FrozenCodeChanged
from harnessad.core.managed_runtime import managed

PROTOCOL = 'process_local_stable_file_verification_v1'
CHUNK_BYTES = 1024 * 1024
MIN_STABILITY_NS = 2_000_000_000
_DIGEST = re.compile(r'[0-9a-f]{64}')
_STRICT_SUFFIXES = {'.bin', '.ckpt', '.pt', '.py', '.pyc', '.pth', '.safetensors'}
_STRICT_NAMES = {'config.json', 'current.json', 'episode.json', 'pipeline_status.json',
                 'references.json', 'state.json', 'status.json', 'usage.json'}

def _signature(value):
    return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns,
            value.st_ctime_ns, value.st_mode)

def _chain(path):
    current = Path(path.anchor)
    result = []
    for index, part in enumerate(path.parts[1:]):
        current = current/part
        value = os.lstat(current)
        final = index == len(path.parts)-2
        if stat.S_ISLNK(value.st_mode):
            result.append((str(current), _signature(value), os.readlink(current)))
        elif final:
            result.append((str(current), _signature(value), None))
        else:
            if not stat.S_ISDIR(value.st_mode): raise FrozenCodeChanged('Verification parent is not a directory')
            result.append((str(current), (value.st_dev, value.st_ino, value.st_mode), None))
    return tuple(result)

@dataclass(frozen=True)
class _Metadata:
    lexical: str
    target: str
    path_chain: tuple
    target_chain: tuple
    file: tuple

def _metadata(path):
    target = path.resolve(strict=True)
    value = os.stat(target, follow_symlinks=False)
    if not stat.S_ISREG(value.st_mode): raise FrozenCodeChanged('Verification requires a regular file')
    chain = _chain(path)
    target_chain = chain if path == target else _chain(target)
    return _Metadata(str(path), str(target), chain, target_chain, _signature(value))

def strict_file(path):
    name = Path(path).name.casefold()
    return Path(path).suffix.casefold() in _STRICT_SUFFIXES or name in _STRICT_NAMES

def _now_ns(): return time.time_ns()

def _stable(metadata, now):
    return now-max(metadata.file[3], metadata.file[4]) >= MIN_STABILITY_NS

class VerificationCache:
    def __init__(self, max_entries=16384):
        if type(max_entries) is not int or max_entries < 1:
            raise ValueError('Verification cache size must be positive')
        self.max_entries = max_entries
        self._lock = threading.RLock()
        self._entries = OrderedDict()
        self._counts = Counter()
        self._pid = os.getpid()
        if hasattr(os, 'register_at_fork'):
            reference = weakref.ref(self)
            def child():
                cache = reference()
                if cache is not None: cache._forked()
            os.register_at_fork(after_in_child=child)

    def _forked(self):
        self._lock = threading.RLock()
        self._entries = OrderedDict()
        self._counts = Counter()
        self._pid = os.getpid()

    def _process(self):
        if self._pid != os.getpid(): self._forked()

    @property
    def stats(self):
        self._process()
        with self._lock:
            return dict(protocol=PROTOCOL, pid=self._pid, entries=len(self._entries),
                minimum_stability_seconds=MIN_STABILITY_NS/1e9,
                stability='mtime_and_ctime_older_than_grace_and_unchanged_open_path',
                **{key:self._counts[key] for key in
                   ('requests','cache_hits','full_hashes','bytes_hashed','open_checks','rejections','recent_write_bypasses')})

    def clear(self):
        self._process()
        with self._lock: self._entries.clear(); self._counts.clear()

IMMUTABLE_FILES = VerificationCache()
_STRICT_FILES = VerificationCache(max_entries=1)

def _hash_fd(fd):
    result = hashlib.sha256(); size = 0
    while True:
        block = os.read(fd, CHUNK_BYTES)
        if not block: break
        result.update(block); size += len(block)
    return result.hexdigest(), size

def verify_file(path, expected, *, cache=None):
    if managed():
        if not Path(path).is_file():
            raise FileNotFoundError(path)
        return expected
    if not isinstance(expected, str) or not _DIGEST.fullmatch(expected):
        raise FrozenCodeChanged('Verification requires a valid host-bound SHA-256')
    if cache is not None and not isinstance(cache, VerificationCache):
        raise TypeError('Verification cache must be process-local VerificationCache')
    path = Path(os.path.abspath(os.fspath(path)))
    active = cache if cache is not None else _STRICT_FILES
    active._process()
    with active._lock:
        active._counts['requests'] += 1
        fd = None
        try:
            before = _metadata(path)
            reusable = cache is not None and not strict_file(path) and not strict_file(before.target)
            key = (before.lexical, before.target, expected)
            if reusable and not _stable(before, _now_ns()):
                active._counts['recent_write_bypasses'] += 1
                active._entries.pop(key, None)
                reusable = False
            known = active._entries.get(key) if reusable else None
            flags = os.O_RDONLY | getattr(os, 'O_CLOEXEC', 0) | getattr(os, 'O_NONBLOCK', 0)
            fd = os.open(path, flags); active._counts['open_checks'] += 1
            opened = os.fstat(fd)
            if not stat.S_ISREG(opened.st_mode) or _signature(opened) != before.file:
                raise FrozenCodeChanged('File changed before verification opened it: '+str(path))
            if known == before:
                actual = expected
            else:
                active._counts['full_hashes'] += 1
                actual, size = _hash_fd(fd)
                active._counts['bytes_hashed'] += size
            after_fd = os.fstat(fd)
            after = _metadata(path)
            if _signature(after_fd) != before.file or after != before:
                raise FrozenCodeChanged('File or path changed while being verified: '+str(path))
            if actual != expected:
                raise FrozenCodeChanged('Verified file SHA-256 differs from its host receipt: '+str(path))
            if reusable and _stable(after, _now_ns()):
                active._entries[key] = before; active._entries.move_to_end(key)
                while len(active._entries) > active.max_entries: active._entries.popitem(last=False)
                if known == before: active._counts['cache_hits'] += 1
            return actual
        except (OSError, RuntimeError) as exc:
            active._counts['rejections'] += 1
            active._entries.clear()
            if isinstance(exc, FrozenCodeChanged): raise
            raise FrozenCodeChanged('File integrity verification failed: '+str(path)) from exc
        finally:
            if fd is not None: os.close(fd)
