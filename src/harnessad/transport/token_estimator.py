import ast
import base64
import hashlib
import importlib
import inspect
import math
import os
from pathlib import Path
import re
import tempfile
import types
from functools import lru_cache

PROTOCOL = 'offline_token_estimate_v2'
_ASCII_OR_CHARACTER = re.compile(r'[\x00-\x7f]+|[^\x00-\x7f]')
_DENSE_IDENTIFIER = re.compile(r'(?<![A-Za-z0-9])[A-Za-z0-9+/=_-]{24,}(?![A-Za-z0-9])')

def _encoding_name(model):
    model = (model or '').lower()
    if model.startswith(('gpt-4o', 'gpt-4.1', 'gpt-5', 'gpt-6', 'o1', 'o3', 'o4')):
        return 'o200k_base'
    if model.startswith(('gpt-4', 'gpt-3.5')):
        return 'cl100k_base'
    return None

def _ranks_digest(encoding):
    result = hashlib.sha256()
    for token, rank in sorted(encoding._mergeable_ranks.items(), key=lambda item:item[1]):
        result.update(rank.to_bytes(8, 'big')); result.update(len(token).to_bytes(4, 'big')); result.update(token)
    result.update(repr(sorted(encoding._special_tokens.items())).encode())
    result.update(encoding._pat_str.encode())
    return result.hexdigest()

def _offline_tokenizer(name):
    if name is None: return None, None
    try:
        tiktoken = importlib.import_module('tiktoken')
        registry = importlib.import_module('tiktoken.registry')
        ready = getattr(registry, 'ENCODINGS', {}).get(name)
        if ready is not None: return ready, _ranks_digest(ready)
        public = importlib.import_module('tiktoken_ext.openai_public')
        constructor = getattr(public, name)
        tree = ast.parse(inspect.getsource(constructor))
        declarations = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name) and node.func.id == 'load_tiktoken_bpe']
        if len(declarations) != 1: return None, None
        call = declarations[0]
        url = ast.literal_eval(call.args[0])
        expected = next(ast.literal_eval(k.value) for k in call.keywords if k.arg == 'expected_hash')
        directory = os.environ.get('TIKTOKEN_CACHE_DIR', os.environ.get('DATA_GYM_CACHE_DIR',
            str(Path(tempfile.gettempdir())/'data-gym-cache')))
        if not directory: return None, None
        path = Path(directory)/hashlib.sha1(url.encode()).hexdigest()
        if not path.is_file(): return None, None
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected: return None, None
        def local_bpe(location, expected_hash=None):
            if location != url: raise ValueError('Unregistered tokenizer asset')
            return {base64.b64decode(token):int(rank) for token, rank in
                (line.split() for line in data.splitlines() if line)}
        local = types.FunctionType(constructor.__code__,
            dict(constructor.__globals__, load_tiktoken_bpe=local_bpe), constructor.__name__)
        encoding = tiktoken.Encoding(**local())
        return encoding, _ranks_digest(encoding)
    except (ImportError, AttributeError, OSError, ValueError, TypeError, StopIteration, SyntaxError):
        return None, None

def _fallback_count(text):
    units = 0.
    for part in _ASCII_OR_CHARACTER.findall(text):
        if part.isascii():
            units += len(part)/3.
            units += sum(len(m.group())/6. for m in _DENSE_IDENTIFIER.finditer(part))
        else:
            units += max(1.5, len(part.encode('utf-8'))/2.)
    return math.ceil(units*1.15)

class TokenEstimator:
    def __init__(self, model=None):
        self.model = model or 'unspecified'
        name = _encoding_name(model)
        self.encoding, ranks = _offline_tokenizer(name)
        self.metadata = dict(protocol=PROTOCOL, model=self.model,
            backend='local_tiktoken' if self.encoding is not None else 'unicode_script_heuristic',
            encoding=name if self.encoding is not None else None,
            tokenizer_mapping='model_family_proxy_not_provider_confirmed',
            tokenizer_sha256=ranks, text_safety_margin=1.10 if self.encoding is not None else 1.15,
            implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            image_accounting='conservative_image_tiles_v1', token_count_status='estimated_not_provider_confirmed')

    def text(self, value):
        if not value: return 0
        if self.encoding is not None:
            return math.ceil(len(self.encoding.encode(value, disallowed_special=()))*1.10)
        return _fallback_count(value)

@lru_cache(maxsize=32)
def estimator(model=None):
    return TokenEstimator(model)
