from copy import deepcopy
import inspect
import argparse
import json
import os
from pathlib import Path
import socket
import socketserver
import tempfile
import time
import threading
import uuid

from harnessad.models.serving import resident as base
from harnessad.layout import module_command
from harnessad.core.common import (FrozenCodeChanged,digest,read_json,write_json,
    immutable_json,sha,source_identity,executable_path)
from harnessad.core.managed_runtime import managed as managed_runtime, worker_env
from harnessad.inspection.errors import infrastructure_failure
from harnessad.models.detectors import DetectorRegistry,online_asset
from harnessad.models.serving.lifecycle import launch_worker, watch_controller
from harnessad.models.serving.managed_jobs import detector_job, feature_job, jobs_root

ROOT=base.ROOT
SELF=Path(__file__).resolve()
PROTOCOL='split_dino_encoder_reference_cache_v1'

def rpc(spec,request,timeout=1800):
    from harnessad.core.managed_runtime import UnknownRequestOutcome
    try:
        with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as sock:
            sock.settimeout(timeout);sock.connect(spec['socket'])
            sock.sendall(json.dumps(dict(request,token=spec['token'])).encode()+b'\n')
            with sock.makefile('rb') as stream:value=json.loads(stream.readline(1024*1024))
    except (OSError,ValueError) as exc:
        raise UnknownRequestOutcome('Numerical worker outcome is unknown; request was not retried') from exc
    if not isinstance(value,dict):raise UnknownRequestOutcome('Malformed numerical worker receipt; request was not retried')
    if value.get('status')!='ok':
        if value.get('error')=='FrozenCodeChanged':raise FrozenCodeChanged(value.get('message','Numerical source changed'))
        raise ValueError('Numerical worker '+str(value.get('error','failure'))+': '+str(value.get('message',''))[:1000])
    return value

class Slot(base.Slot):
    def call(self,request):
        if self.spec['family']=='anomalydino':
            return dict(rpc(self.spec,request),queue_seconds=0.)
        began=time.monotonic();spec=self.queue.get(timeout=1800)
        waited=time.monotonic()-began
        try:return dict(rpc(spec,request),queue_seconds=waited)
        finally:self.queue.put(spec)

def managed_call(slot, request):
    from harnessad.core.managed_runtime import UnknownRequestOutcome

    try:
        return slot.call(request)
    except UnknownRequestOutcome as exc:
        if Path(request['output']).is_file():
            return dict(reused_result=True)
        raise infrastructure_failure('local detector', exc) from exc

def job_root(run):
    if managed_runtime():
        return jobs_root(run)
    value=Path(run).resolve()/'cache_jobs';value.mkdir(parents=True,exist_ok=True)
    return value

def job(run,kind):
    value=job_root(run)/(kind+'_'+uuid.uuid4().hex);value.mkdir()
    return value

def local_output(run,path,*,fresh=False):
    value=Path(path).resolve()
    if not value.is_relative_to(job_root(run)) or value.suffix!='.npz':
        raise ValueError('Numerical output must remain in registered cache jobs')
    if fresh and value.exists():raise FrozenCodeChanged('Numerical output already exists; refusing to overwrite a known or unknown result')
    return value

def query_features(model,rgb):
    import numpy as np
    tensor,grid=model.prepare_image(rgb)
    query=model.extract_features(tensor).astype('float32')
    if query.ndim!=2 or len(query)!=int(grid[0])*int(grid[1]) or not np.isfinite(query).all():
        raise ValueError('Invalid native DINO query features')
    query/=np.maximum(np.linalg.norm(query,axis=1,keepdims=True),1e-12)
    return query,tuple(int(v) for v in grid),tuple(int(v) for v in rgb.shape)

def native_map(distances,grid,shape):
    import numpy as np
    from harnessad.models.dino_backend import dists2map
    values=np.asarray(distances)
    if (values.dtype!=np.dtype('float32') or values.ndim!=1 or len(grid)!=2 or any(type(v) is not int or v<1 for v in grid)
            or len(values)!=grid[0]*grid[1] or len(shape)!=3 or shape[2]!=3
            or any(type(v) is not int or v<1 for v in shape) or not np.isfinite(values).all()):
        raise ValueError('Invalid DINO map geometry or distances')
    heatmap=dists2map(values.reshape(grid),shape)
    score=float(np.sort(values)[-max(1,len(values)//100):].mean())
    return np.asarray(heatmap,'float32'),np.ones(shape[:2],bool),score

def check_query(path,receipt,image,*,managed=False):
    import numpy as np
    from PIL import Image
    if not managed and receipt.get('output_sha256') != sha(path):
        raise FrozenCodeChanged('DINO query checksum changed')
    with np.load(path,allow_pickle=False) as values:
        query=values['features'].copy();grid=tuple(int(v) for v in values['grid']);shape=tuple(int(v) for v in values['shape'])
    with Image.open(image) as rgb:expected=(rgb.height,rgb.width,3)
    if (query.dtype!=np.dtype('float32') or query.ndim!=2 or len(grid)!=2 or any(v<1 for v in grid) or len(query)!=grid[0]*grid[1]
            or shape!=expected or not np.isfinite(query).all()):
        raise FrozenCodeChanged('DINO query geometry or precision changed')
    return query,grid,shape

class DinoEncoder:

    def __init__(self, factory, *, minimum_free_bytes, gpu_restore_bytes):
        import torch
        if (type(minimum_free_bytes) is not int or type(gpu_restore_bytes) is not int
                or not 0 < minimum_free_bytes < gpu_restore_bytes):
            raise ValueError('Invalid DINO GPU offload and restore thresholds')
        self.torch = torch
        self.factory = factory
        self.minimum_free_bytes = minimum_free_bytes
        self.gpu_restore_bytes = gpu_restore_bytes
        self.cuda_device = 'cuda:0'
        self.lock = threading.Lock()
        self.model = None
        self.key = None
        self.loads = 0

    def _move(self, device):
        self.model.model.to(device)
        self.model.device = device

    def run(self, asset, operation):
        cuda = self.torch.cuda
        with self.lock:
            key = tuple(asset.get(name) for name in ('family', 'checkpoint', 'backbone', 'bank_format'))
            hit = self.model is not None and self.key == key
            if not hit:
                self.model = None
                cuda.empty_cache()
                self.model = self.factory(asset['backbone'], 'cpu')
                self.key = key
                self.loads += 1

            free, _ = cuda.mem_get_info(self.cuda_device)
            if self.model.device == self.cuda_device and free < self.minimum_free_bytes:
                cuda.empty_cache()
                free, _ = cuda.mem_get_info(self.cuda_device)
                if free < self.minimum_free_bytes:
                    self._move('cpu')
                    cuda.empty_cache()

            if self.model.device == self.cuda_device or free >= self.gpu_restore_bytes:
                try:
                    if self.model.device != self.cuda_device:
                        self._move(self.cuda_device)
                    with cuda.stream(cuda.Stream(device=self.cuda_device)):
                        value = operation(self.model)
                    return value, hit, dict(compute_device=self.cuda_device)
                except cuda.OutOfMemoryError:
                    pass
                self._move('cpu')
                cuda.empty_cache()
                reason = 'cuda_oom'
            else:
                reason = 'low_vram'
            return operation(self.model), hit, dict(compute_device='cpu', memory_fallback=reason)

def serve(spec_path):
    watch_controller()
    import numpy as np
    import torch
    from harnessad.models.worker import read_rgb
    from harnessad.models.serving.durable_rpc import write_npz
    spec = read_json(spec_path)
    config = read_json(spec['config'])
    managed = bool(spec.get('managed'))
    if not managed and digest(config) != spec['config_identity']:
        raise FrozenCodeChanged('DINO service configuration changed')
    if spec['family']!='anomalydino':raise ValueError('DINO service requires the DINO model family')
    if not managed and os.environ.get('CUDA_VISIBLE_DEVICES')!=spec['gpu_uuid']:raise ValueError('DINO GPU placement changed')
    torch.cuda.set_device(0)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from harnessad.models.dino_backend import LocalDINOv2
    engine = DinoEncoder(LocalDINOv2, **spec['memory_residency'])
    from harnessad.models.read_write import ReadWriteLock
    category_locks = {}
    category_gate = threading.Lock()

    def category_lock(category_id):
        with category_gate:
            return category_locks.setdefault(category_id, ReadWriteLock())

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            started=time.monotonic()
            try:
                request=json.loads(self.rfile.readline(1024*1024))
                if spec.get('token') is not None and request.get('token')!=spec['token']:raise ValueError('DINO service authentication failed')
                action=request.get('action');hit=None
                if action=='health':result={}
                elif action=='query':
                    asset=config['assets'][request['model_id']]
                    if asset.get('family')!='anomalydino' or asset.get('bank_format')!='online_normal_references_v1':raise ValueError('Only online DINO query encoding is available')
                    context=request.get('online_context')
                    if not isinstance(context,dict) or not Path(context.get('store','')).resolve().is_relative_to(Path(spec['run']).resolve()):raise ValueError('DINO task reference context escaped this run')
                    if not managed:
                        effective=dict(config,_online_task=context);base.asset_identity(asset,effective,request['sample'])
                    from harnessad.workflows.normal_regions import validate_inference_request
                    validate_inference_request(asset,request)
                    output=local_output(spec['run'],request['output'],fresh=True)
                    image = read_rgb(request['image'])
                    with category_lock(context['category']['id']).read():
                        (query,grid,shape), hit, residency = engine.run(asset, lambda model: query_features(model, image))
                    write_npz(output, features=query, grid=np.array(grid), shape=np.array(shape))
                    result=dict(query_features=len(query),query_dimensions=query.shape[1],**residency)
                    if not managed:
                        result['output_sha256'] = sha(output)
                elif action=='extract':
                    asset=config['assets'][request['model_id']]
                    if asset.get('family')!='anomalydino':raise ValueError('Wrong feature backbone')
                    output=local_output(spec['run'],request['output'],fresh=True)
                    from harnessad.models.online_features import extract_features
                    category_id=request.get('category_id',request['output'])
                    inputs = dict(asset=asset, images=request['images'])
                    with category_lock(category_id).write():
                        _, hit, residency = engine.run(asset, lambda model: extract_features(inputs, output, model=model))
                    result = dict(residency)
                    if not managed:
                        result['output_sha256'] = sha(output)
                elif action=='map':
                    source=local_output(spec['run'],request['distances']);output=local_output(spec['run'],request['output'],fresh=True)
                    if not managed and request['distances_sha256'] != sha(source):
                        raise FrozenCodeChanged('DINO map distances changed')
                    with np.load(source,allow_pickle=False) as values:distances=values['distances'].copy()
                    heatmap,valid,score=native_map(distances,request['grid'],request['shape'])
                    write_npz(output, heatmap=heatmap, valid=valid, score=np.array(score))
                    result=dict(shape=list(heatmap.shape))
                    if not managed:
                        result['output_sha256'] = sha(output)
                else:raise ValueError('Unknown DINO service operation')
                free,total=torch.cuda.mem_get_info()
                result.update(status='ok',family='anomalydino',pid=os.getpid(),gpu=spec['gpu'],gpu_uuid=spec['gpu_uuid'],
                    model_loads=engine.loads,cache_hit=hit,seconds=time.monotonic()-started,free_device_bytes=free,total_device_bytes=total)
            except Exception as exc:
                import traceback;traceback.print_exc();result=dict(status='error',error=type(exc).__name__,message=str(exc)[:1200])
            self.wfile.write(json.dumps(result).encode()+b'\n')
    import shutil
    import signal
    from harnessad.models.serving.reference_cache import BoundedServer
    sock_path = Path(spec['socket'])
    try:
        with BoundedServer(spec['socket'],Handler,None,max_workers=spec['read_concurrency']) as server:
            os.chmod(spec['socket'],0o600)
            signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=server.shutdown, daemon=True).start())
            write_json(Path(spec_path).with_suffix('.ready.json'),dict(pid=os.getpid(),family='anomalydino',gpu=spec['gpu']))
            server.serve_forever(.5)
    finally:
        sock_path.unlink(missing_ok=True)
        if sock_path.parent.name.startswith('harnessad-sock-'):
            shutil.rmtree(sock_path.parent, ignore_errors=True)

def start_dino_service(run, folder, gpu, config, *, config_path=None, managed=False):
    run=Path(run).resolve();folder=Path(folder).resolve();folder.mkdir(parents=True,exist_ok=True);job_root(run)
    asset = next(a for a in config['assets'].values()
                 if a['family']=='anomalydino' and a.get('mode')!='precomputed')
    service_config=read_json(Path(__file__).resolve().parents[2]/'configs/serving/dino.json')
    sock_dir = Path(tempfile.mkdtemp(prefix='harnessad-sock-'))
    spec=dict(read_concurrency=service_config['read_concurrency'],memory_residency=service_config['memory_residency'],
        family='anomalydino',gpu=gpu['index'],gpu_uuid=gpu['uuid'],run=str(run),
        config=str(config_path if config_path is not None else run / 'config.json'),
        token=uuid.uuid4().hex,socket=str(sock_dir/'cached-dino.sock'))
    if managed:
        spec['managed'] = True
    else:
        spec.update(config_identity=digest(config), core_identity=source_identity(),
                    files={str(SELF):sha(SELF),str(Path(base.__file__)):sha(base.__file__)})
    path=folder/'anomalydino.spec.json';immutable_json(path,spec);os.chmod(path,0o600)
    command=module_command('harnessad.models.serving.cached_resident','serve','--spec',path,python=executable_path(asset['python']))
    env=worker_env(dict(os.environ,CUDA_VISIBLE_DEVICES=gpu['uuid'],CUDA_DEVICE_ORDER='PCI_BUS_ID'))
    with (folder/'anomalydino.log').open('ab',buffering=0) as log:
        child=launch_worker(command,cwd=ROOT,env=env,log=log,managed=managed)
    try:
        spec.update(pid=child.pid,command=command,spec_file=str(path));write_json(folder/'anomalydino.launch.json',spec);os.chmod(folder/'anomalydino.launch.json',0o600)
        deadline=time.monotonic()+180
        while time.monotonic()<deadline:
            if child.poll() is not None:raise RuntimeError('DINO encoder service exited')
            if Path(spec['socket']).exists():
                try:
                    rpc(spec, dict(action='health'), timeout=3)
                    if managed:
                        spec['_process'] = child
                    return spec
                except Exception:
                    if child.poll() is not None:raise RuntimeError('DINO encoder service exited during readiness')
            time.sleep(.25)
        raise RuntimeError('DINO encoder service startup timed out')
    except BaseException:
        base.stop_started_child(child)
        raise

def build_registry(plan,cache_spec,scope_provider,*,cache_client=None,slots=None):
    from harnessad.models.serving.reference_cache import Client, ReferenceCacheFailure
    import numpy as np
    slots=slots or {family:Slot(spec) for family,spec in plan['workers'].items()}
    cache=cache_client or Client(cache_spec)
    try:sample_provider=bool(inspect.signature(scope_provider).parameters)
    except (TypeError,ValueError):sample_provider=False
    root=Path(plan['run']).resolve()
    managed = bool(plan.get('managed'))
    class CachedRegistry(DetectorRegistry):
        def predict(self,model_id,image,sample):
            started=time.monotonic();base_asset=self.config['assets'][model_id]
            if base_asset.get('mode') == 'precomputed':
                return super().predict(model_id, image, sample)
            scope=deepcopy(scope_provider(sample) if sample_provider else scope_provider()) if base_asset['family']=='anomalydino' else None
            if base_asset['family']=='anomalydino' and not isinstance(scope,dict):raise FrozenCodeChanged('DINO request lacks a host subclass cache scope')
            asset=online_asset(self.config,base_asset,sample);identity=base.asset_identity(asset,self.config,sample)
            request=dict(model_id=model_id,image=str(image),sample=sample,source=sample['source'],dataset_isolation=self.config.get('dataset_isolation',{}))
            if managed:
                return self._predict_managed(model_id, image, sample, asset, scope, request)
            folder=job(root,'detector');request['output']=str(folder/'result.npz')
            if asset['family']=='anomalydino':
                request.update(action='query',output=str(folder/'query.npz'),image_sha256=sha(image),online_context=self.config['_online_task'],source_scope=scope)
                immutable_json(folder/'query_intent.json',dict(request,reference_ids=[s['id'] for s in asset['reference_shards']],asset_identity=identity))
                encoded=slots['anomalydino'].call(request)
                immutable_json(folder/'query_receipt.json',encoded)
                query,grid,shape=check_query(request['output'],encoded,image)
                search_binding={}
                if 'group_id' in scope:
                    search_binding=dict(task_identity=digest(sample),snapshot_identity=self.config['_online_task']['snapshot']['identity'])
                try:
                    distances,search=cache.search(query,asset['reference_shards'],scope,asset.get('reference_block',2048),**search_binding)
                except ReferenceCacheFailure as exc:
                    raise infrastructure_failure('dino_reference_search', exc) from exc
                immutable_json(folder/'search_receipt.json',dict(telemetry=search,source_scope=scope,reference_count=sum(s['count'] for s in asset['reference_shards'])))
                distance_path=folder/'distances.npz';np.savez_compressed(distance_path,distances=distances)
                mapped=slots['anomalydino'].call(dict(action='map',distances=str(distance_path),distances_sha256=sha(distance_path),
                    output=str(folder/'result.npz'),grid=list(grid),shape=list(shape),source_scope=scope))
                heatmap,valid,score=base.checked_arrays(folder/'result.npz',mapped,image)
                immutable_json(folder/'map_receipt.json',mapped)
                runtime=dict(encoded,seconds=float(encoded.get('seconds',0))+float(search.get('compute_seconds',search.get('seconds',0)))+float(mapped.get('seconds',0)),
                    queue_seconds=sum(float(v.get('queue_seconds',0)) for v in (encoded,search,mapped)),
                    wall_seconds=time.monotonic()-started,query_encoding=encoded,reference_search=search,map_reconstruction=mapped,
                    source_scope=scope,cache_execution_identity=cache_spec.get('identity'),backend=PROTOCOL)
            else:
                request['action']='infer';runtime=slots[asset['family']].call(request)
                heatmap,valid,score=base.checked_arrays(request['output'],runtime,image)
            base.record_execution_event(dict(runtime,model_id=model_id,asset_identity=identity,execution_identity=plan['identity']),sample)
            return dict(heatmap=heatmap,valid=valid,image_score=float(score),asset_identity=identity,
                model_family=asset['family'],model_id=model_id,provenance=asset['provenance'],calibrated_probability=None)

        def _predict_managed(self, model_id, image, sample, asset, scope, request):
            from harnessad.models.serving.durable_rpc import write_npz

            revision = self.config.get('_online_task', {}).get('snapshot', {}).get('revision', 0)
            folder = detector_job(self.config, model_id, image, revision)
            output = folder / 'result.npz'
            runtime = dict(reused_result=True)
            identity = model_id
            if not output.is_file():
                if asset['family'] == 'anomalydino':
                    source = folder / 'query.npz'
                    encoded = dict(reused_result=True)
                    if not source.is_file():
                        encoded = managed_call(slots['anomalydino'], dict(
                            request, action='query', output=str(source),
                            online_context=self.config['_online_task']))
                    query, grid, shape = check_query(source, encoded, image, managed=True)
                    try:
                        distances, search = cache.search_managed(
                            query, asset['reference_shards'], scope, folder, asset.get('reference_block', 2048))
                    except ReferenceCacheFailure as exc:
                        raise infrastructure_failure('dino_reference_search', exc) from exc
                    source = folder / 'distances.npz'
                    write_npz(source, distances=distances)
                    mapped = managed_call(slots['anomalydino'], dict(
                        action='map', distances=str(source), output=str(output), grid=list(grid), shape=list(shape)))
                    runtime = dict(query_encoding=encoded, reference_search=search, map_reconstruction=mapped)
                else:
                    runtime = managed_call(slots[asset['family']], dict(request, action='infer', output=str(output)))
            heatmap, valid, score = base.checked_arrays(output, runtime, image, managed=True)
            base.record_execution_event(dict(runtime, model_id=model_id, asset_identity=identity,
                                             backend=PROTOCOL), sample)
            return dict(heatmap=heatmap, valid=valid, image_score=float(score), asset_identity=identity,
                        model_family=asset['family'], model_id=model_id, provenance=asset['provenance'],
                        calibrated_probability=None)

    def extract(asset,images):
        from harnessad.models.serving.durable_rpc import extract as durable_extract
        from harnessad.models.online_features import CATEGORY
        category_id=CATEGORY.get()
        def execute(request):
            return slots['anomalydino'].call(dict(request,category_id=category_id) if category_id is not None else request)
        if managed:
            from harnessad.models.online_features import extract_local, read_features
            folder = feature_job(asset)
            if folder is None:
                return extract_local(asset, images)
            output = folder / 'features.npz'
            if not output.is_file():
                managed_call(slots['anomalydino'], dict(action='extract', model_id=plan['dino_model'],
                    images=list(map(str, images)), output=str(output), category_id=category_id))
            return read_features(output)
        features,geometry,runtime,reused=durable_extract(plan,asset,images,execute)
        if not reused:
            with (Path(plan['folder'])/'feature_execution.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(runtime,execution_identity=plan['identity']))+'\n')
        return features,geometry
    return CachedRegistry,extract

def install(plan,cache_spec,scope_provider):
    registry,extract=build_registry(plan,cache_spec,scope_provider)
    from harnessad.models.detectors import configure_services
    configure_services(registry,extract)
    return registry

def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('command',choices=('serve',));parser.add_argument('--spec',required=True);args=parser.parse_args();serve(Path(args.spec))

if __name__=='__main__':main()
