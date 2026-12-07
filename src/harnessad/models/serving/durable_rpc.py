from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from zipfile import BadZipFile
import fcntl
import json
import os
import shutil
import tempfile

import numpy as np

from harnessad.core.common import FrozenCodeChanged,digest,immutable_json,read_json,resolve,sha
from harnessad.core.managed_runtime import UnknownRequestOutcome

PROTOCOL='durable_numerical_features_v1'
SEARCH_PROTOCOL = 'durable_reference_search_v1'

def _sealed(value):
    return dict(value,identity=digest(value))

@contextmanager
def locked_job(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / '.request.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield

def _sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)

def write_npz(path, **arrays):
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix='.npz-')
    try:
        with os.fdopen(fd, 'wb') as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _sync_directory(path.parent)
    finally:
        Path(temporary).unlink(missing_ok=True)

def search_binding(query, request):
    scope = {key: value for key, value in request['scope'].items() if key not in ('engine_id', 'generation')}
    return dict(protocol=SEARCH_PROTOCOL, scope=scope, task_identity=request.get('task_identity'),
                snapshot_identity=request.get('snapshot_identity'), block=request['block'],
                ordered_shards_sha256=digest(request['reference_shards']),
                query_shape=list(query.shape), query_fp32_sha256=sha256(memoryview(query).cast('B')).hexdigest())

def search_folder(jobs, search_id):
    if (not isinstance(search_id, str) or len(search_id) != 64
            or any(char not in '0123456789abcdef' for char in search_id)):
        raise ValueError('Invalid reference search identity')
    folder = jobs / ('search_' + search_id)
    if folder.resolve() != folder:
        raise FrozenCodeChanged('Durable reference search directory changed')
    return folder

def prepare_search(folder, binding, request):
    intent = _sealed(dict(protocol=SEARCH_PROTOCOL, binding=binding,
                          request_identity=digest(request), request=request))
    immutable_json(folder / 'prepared.json', intent)
    _sync_directory(folder)
    _sync_directory(folder.parent)
    return intent

def read_search_intent(folder):
    intent = read_json(folder / 'prepared.json')
    request = intent['request']
    binding = intent['binding']
    if (intent.get('identity') != digest({key: value for key, value in intent.items() if key != 'identity'})
            or intent.get('protocol') != SEARCH_PROTOCOL or binding.get('protocol') != SEARCH_PROTOCOL
            or request.get('action') != 'search' or intent['request_identity'] != digest(request)
            or folder.name != 'search_' + digest(binding) or request.get('search_id') != digest(binding)
            or Path(request['query']) != folder / 'query.npz'
            or Path(request['output']) != folder / 'distances.npz'):
        raise FrozenCodeChanged('Durable reference search intent changed')
    return intent

def search_claim(folder, intent, request_id):
    claim = _sealed(dict(protocol=SEARCH_PROTOCOL, prepared_identity=intent['identity'], request_id=request_id))
    immutable_json(folder / 'server_claim.json', claim)
    _sync_directory(folder)

def publish_search_result(folder, intent, request_id, reply):
    value = _sealed(dict(protocol=SEARCH_PROTOCOL, prepared_identity=intent['identity'],
                         request_identity=intent['request_identity'], request_id=request_id, reply=reply))
    immutable_json(folder / 'server_result.json', value)
    _sync_directory(folder)

def _search_distances(folder, request, reply, query_count):
    query, output = folder / 'query.npz', folder / 'distances.npz'
    if (Path(request['query']) != query or Path(request['output']) != output
            or query.resolve() != query or output.resolve() != output
            or request['query_sha256'] != sha(query) or reply.get('output_sha256') != sha(output)
            or any(reply.get(key) != request.get(key)
                   for key in ('task_identity', 'snapshot_identity', 'query_sha256'))
            or reply.get('query_features') != query_count
            or reply.get('reference_features') != sum(shard['count'] for shard in request['reference_shards'])):
        raise FrozenCodeChanged('Reference search result identity, checksum or count changed')
    with np.load(output, allow_pickle=False) as stored:
        if stored.files != ['distances']:
            raise FrozenCodeChanged('Reference search result fields changed')
        distances = stored['distances']
    if distances.dtype != np.float32 or distances.shape != (query_count,) or not np.isfinite(distances).all():
        raise FrozenCodeChanged('Reference search result must be finite FP32 distances')
    return distances

def read_search_result(folder, intent):
    path = folder / 'server_result.json'
    if not path.is_file():
        return None
    try:
        server = read_json(path)
        claim = read_json(folder / 'server_claim.json')
        if (any(value.get('identity') != digest({k: v for k, v in value.items() if k != 'identity'})
                or value.get('protocol') != SEARCH_PROTOCOL
                or value.get('prepared_identity') != intent['identity'] for value in (server, claim))
                or server['request_identity'] != intent['request_identity']
                or server['request_id'] != claim['request_id']):
            raise FrozenCodeChanged('Reference search server receipt changed')
        reply = server['reply']
        distances = _search_distances(folder, intent['request'], reply, intent['binding']['query_shape'][0])
    except (AttributeError, BadZipFile, KeyError, OSError, TypeError, ValueError) as exc:
        raise FrozenCodeChanged('Reference search evidence is unreadable') from exc
    return distances, reply

def _read(path):
    value=read_json(path)
    return value

def _features(path,receipt):
    with np.load(path,allow_pickle=False) as values:
        features=values['features'].copy();geometry=json.loads(str(values['geometry']))
    if features.ndim!=2 or not len(features) or not np.isfinite(features).all():
        raise FrozenCodeChanged('Numerical feature output is invalid')
    return features,geometry

def extract(plan,asset,images,execute):
    run=Path(plan['run']).resolve()
    sources=[Path(path).resolve() for path in images]
    if not sources:raise ValueError('Feature extraction requires input images')
    checksums=[sha(path) for path in sources]
    binding=dict(protocol=PROTOCOL,run=str(run),execution=plan['identity'],model_id=plan['dino_model'],
        asset=digest(asset),ordered_image_sha256=checksums)
    task_identity=digest(binding)
    folder=run/'cache_jobs'/('features_'+task_identity)
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'.request.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        inputs=[dict(path=str(folder/f'input_{index:04d}.png'),sha256=checksum) for index,checksum in enumerate(checksums)]
        request=dict(action='extract',model_id=plan['dino_model'],images=[item['path'] for item in inputs],
            output=str(folder/'features.npz'))
        intent=_sealed(dict(protocol=PROTOCOL,task_identity=task_identity,binding=binding,
            request_identity=digest(request),request=request,inputs=inputs,status='prepared'))
        prepared=folder/'prepared.json';result_path=folder/'result.json'
        if prepared.exists():
            for item in inputs:
                if not Path(item['path']).is_file():
                    raise FileNotFoundError(item['path'])
            if not result_path.exists():
                raise UnknownRequestOutcome('Numerical feature request was prepared without a confirmed result; it was not resent')
            result=_read(result_path)
            if result.get('protocol')!=PROTOCOL or result.get('status')!='completed':
                raise FrozenCodeChanged('Completed numerical feature binding changed')
            features,geometry=_features(request['output'],result['receipt'])
            return features,geometry,result['receipt'],True
        if result_path.exists() or Path(request['output']).exists():
            raise FrozenCodeChanged('Numerical feature output has no prepared request')
        for source,item in zip(sources,inputs):
            target=Path(item['path'])
            if not target.exists():
                fd,temporary=tempfile.mkstemp(dir=folder,prefix='.input-')
                try:
                    with os.fdopen(fd,'wb') as output,source.open('rb') as original:
                        shutil.copyfileobj(original,output);output.flush();os.fsync(output.fileno())
                    os.replace(temporary,target)
                finally:
                    if Path(temporary).exists():Path(temporary).unlink()
        immutable_json(prepared,intent)
        try:
            receipt=execute(request)
        except (OSError,ValueError) as exc:
            raise UnknownRequestOutcome('Numerical feature request outcome is unknown; it was not retried') from exc
        features,geometry=_features(request['output'],receipt)
        result=_sealed(dict(protocol=PROTOCOL,task_identity=task_identity,prepared_identity=intent['identity'],
            request_identity=intent['request_identity'],output=request['output'],receipt=receipt,status='completed'))
        immutable_json(result_path,result)
        return features,geometry,receipt,False
