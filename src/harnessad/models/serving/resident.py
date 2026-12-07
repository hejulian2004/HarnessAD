import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import queue
import socketserver
import sys
import subprocess
import tempfile
import time
import uuid

from harnessad.core.common import FrozenCodeChanged,digest,read_json,write_json,immutable_json,sha,source_identity,executable_path
from harnessad.models.detectors import DetectorRegistry,online_asset
from harnessad.models.serving.gpu_pool import rpc,record_execution_event
from harnessad.models.serving.lifecycle import launch_worker, release_controller_pipe, watch_controller
from harnessad.core.managed_runtime import managed as managed_runtime, worker_env
from harnessad.inspection.routing import applicability_error

from harnessad.core.common import ROOT, contained
from harnessad.layout import module_command
from harnessad.core.json_store import JsonStore
SELF=Path(__file__).resolve()
PROTOCOL='two_gpu_online_resident_handoff_v1'
PLACEMENT={'anomalydino':2,'anomalyvfm':3}

def asset_identity(asset,config,sample):
    error=applicability_error(asset,config,sample)
    if error:raise ValueError(error)
    if managed_runtime():
        return str(asset.get('checkpoint', asset.get('backbone', asset['family'])))
    return digest(asset)

def bound_context(config,request,run,*,managed=False):
    asset=config['assets'][request['model_id']]
    effective=config
    if asset.get('bank_format')=='online_normal_references_v1':
        context=request.get('online_context')
        if not isinstance(context,dict):raise ValueError('Online DINO needs a task reference context')
        if not Path(context['store']).resolve().is_relative_to(Path(run).resolve()):
            raise ValueError('Reference store is outside this campaign')
        effective=deepcopy(config);effective['_online_task']=context
        if 'reference_block' in request:
            block=request['reference_block']
            if type(block) is not int or block<1:raise ValueError('Invalid reference block')
            effective['online_reference_bank']['reference_block']=block
        asset=online_asset(effective,asset,request['sample'])
    asset_identity(asset,effective,request['sample'])
    return asset

def checked_arrays(output,receipt,image,*,managed=False):
    import numpy as np
    from PIL import Image
    if not managed and not managed_runtime() and receipt.get('output_sha256') != sha(output):
        raise FrozenCodeChanged('Numerical heatmap output checksum changed')
    with np.load(output,allow_pickle=False) as values:
        heatmap,valid,score=values['heatmap'].copy(),values['valid'].astype(bool),float(values['score'])
    with Image.open(image) as rgb:expected=(rgb.height,rgb.width)
    if heatmap.shape!=expected or valid.shape!=expected or not np.isfinite(heatmap).all() or not np.isfinite(score):
        raise ValueError('Invalid resident native map')
    return heatmap,valid,score

def serve(spec_path):
    watch_controller()
    import numpy as np
    import torch
    from harnessad.models.serving.resident_models import ResidentModel
    spec=read_json(spec_path)
    config=read_json(spec['config'])
    managed = bool(spec.get('managed'))
    if not managed and digest(config) != spec['config_identity']:
        raise FrozenCodeChanged('Numerical service configuration changed')
    if not managed and os.environ.get('CUDA_VISIBLE_DEVICES')!=spec['gpu_uuid']:raise ValueError('GPU placement changed')
    torch.cuda.set_device(0);engine=ResidentModel(spec['family'])
    def load_dino(asset):
        fields = {name: asset.get(name) for name in ('family', 'checkpoint', 'backbone', 'bank_format')}
        key = tuple(fields.values()) if managed else digest(fields)
        if engine.model is None or engine.key!=key:
            from harnessad.models.dino_backend import LocalDINOv2
            engine.model=LocalDINOv2(asset['backbone'],'cuda:0');engine.key=key;engine.loads+=1
    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            started=time.monotonic()
            try:
                req=json.loads(self.rfile.readline(1024*1024))
                if spec.get('token') is not None and req.get('token')!=spec['token']:raise ValueError('Service authentication failed')
                action=req.get('action','infer')
                hit=None
                if action=='health':reply={}
                elif action=='extract':
                    asset=config['assets'][req['model_id']]
                    if spec['family']!='anomalydino' or asset['family']!='anomalydino':raise ValueError('Wrong feature service')
                    hit=engine.model is not None;load_dino(asset)
                    from harnessad.models.online_features import extract_features
                    extract_features(dict(asset=asset, images=req['images']), req['output'], model=engine.model)
                    reply={} if managed else dict(output_sha256=sha(req['output']))
                elif action=='infer':
                    asset=bound_context(config,req,spec['run'],managed=managed)
                    if asset['family']!=spec['family']:raise ValueError('Wrong detector family')
                    from harnessad.workflows.normal_regions import validate_inference_request
                    validate_inference_request(asset,req)
                    heatmap,valid,score,hit=engine.predict(asset,req['image'])
                    arrays = dict(heatmap=heatmap, valid=valid, score=np.array(score))
                    if managed:
                        from harnessad.models.serving.durable_rpc import write_npz
                        write_npz(Path(req['output']), **arrays)
                        reply = dict(shape=list(heatmap.shape))
                    else:
                        np.savez_compressed(req['output'], **arrays)
                        reply = dict(output_sha256=sha(req['output']), shape=list(heatmap.shape))
                else:raise ValueError('Unregistered operation')
                torch.cuda.synchronize();free,total=torch.cuda.mem_get_info()
                reply.update(status='ok',pid=os.getpid(),family=spec['family'],gpu=spec['gpu'],gpu_uuid=spec['gpu_uuid'],
                    model_loads=engine.loads,cache_hit=hit,free_device_bytes=free,total_device_bytes=total,
                    seconds=time.monotonic()-started)
            except Exception as exc:
                import traceback;traceback.print_exc()
                reply=dict(status='error',error=type(exc).__name__,message=str(exc)[:1200])
            self.wfile.write(json.dumps(reply).encode()+b'\n')
    import shutil
    import signal
    import threading
    sock_path = Path(spec['socket'])
    try:
        with socketserver.UnixStreamServer(spec['socket'],Handler) as server:
            os.chmod(spec['socket'],0o600)
            signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=server.shutdown, daemon=True).start())
            write_json(Path(spec_path).with_suffix('.ready.json'),dict(pid=os.getpid(),family=spec['family'],gpu=spec['gpu']))
            server.serve_forever(.5)
    finally:
        sock_path.unlink(missing_ok=True)
        if sock_path.parent.name.startswith('harnessad-sock-'):
            shutil.rmtree(sock_path.parent, ignore_errors=True)

class Slot:
    def __init__(self,spec):self.spec=spec;self.queue=queue.Queue(maxsize=1);self.queue.put(spec)
    def call(self,request):
        began=time.monotonic();spec=self.queue.get(timeout=1800)
        try:
            waited=time.monotonic()-began
            return dict(rpc(spec,request),queue_seconds=waited)
        finally:self.queue.put(spec)

def build_registry(plan):
    slots={f:Slot(v) for f,v in plan['workers'].items()}
    class ResidentRegistry(DetectorRegistry):
        def predict(self,model_id,image,sample):
            base=self.config['assets'][model_id]
            if base.get('mode')=='precomputed':return super().predict(model_id,image,sample)
            asset=online_asset(self.config,base,sample);identity=asset_identity(asset,self.config,sample)
            request=dict(model_id=model_id,image=str(image),sample=sample,source=sample['source'],
                dataset_isolation=self.config.get('dataset_isolation',{}))
            if asset.get('bank_format')=='online_normal_references_v1':
                request.update(online_context=self.config['_online_task'],reference_block=asset['reference_block'])
            with tempfile.TemporaryDirectory(prefix='harnessad-resident-result-') as folder:
                output=Path(folder)/'result.npz';request['output']=str(output)
                runtime=slots[asset['family']].call(request)
                heatmap,valid,score=checked_arrays(output,runtime,image)
            record_execution_event(dict(runtime,model_id=model_id,asset_identity=identity,
                execution_identity=plan['identity']),sample)
            return dict(heatmap=heatmap,valid=valid,image_score=score,asset_identity=identity,
                model_family=asset['family'],model_id=model_id,provenance=asset['provenance'],calibrated_probability=None)
    def extract(asset,images):
        from harnessad.models.serving.durable_rpc import extract as durable_extract
        features,geometry,runtime,reused=durable_extract(plan,asset,images,slots['anomalydino'].call)
        if not reused:
            with (Path(plan['folder'])/'feature_execution.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(runtime,execution_identity=plan['identity']))+'\n')
        return features,geometry
    return ResidentRegistry,extract

def install(plan):
    from harnessad.models.detectors import configure_services
    registry,extract=build_registry(plan)
    configure_services(registry,extract)
    return registry

def start_service(run, folder, family, gpu, config, *, config_path=None, managed=False):
    folder.mkdir(parents=True,exist_ok=True)
    asset = next(a for a in config['assets'].values()
                 if a['family']==family and a.get('mode')!='precomputed')
    sock_dir = Path(tempfile.mkdtemp(prefix='harnessad-sock-'))
    spec=dict(family=family,gpu=gpu['index'],gpu_uuid=gpu['uuid'],run=str(run),
        config=str(config_path if config_path is not None else run / 'config.json'),
        token=uuid.uuid4().hex,socket=str(sock_dir/'resident.sock'))
    if managed:
        spec['managed'] = True
    else:
        spec.update(config_identity=digest(config), core_identity=source_identity(), files={str(SELF):sha(SELF)})
    path=folder/(family+'.spec.json');immutable_json(path,spec);os.chmod(path,0o600)
    command=module_command('harnessad.models.serving.resident','serve','--spec',path,python=executable_path(asset['python']))
    env=worker_env(dict(os.environ,CUDA_VISIBLE_DEVICES=gpu['uuid'],CUDA_DEVICE_ORDER='PCI_BUS_ID'))
    with (folder/(family+'.log')).open('ab',buffering=0) as log:
        child=launch_worker(command,cwd=ROOT,env=env,log=log,managed=managed)
    try:
        spec.update(pid=child.pid,command=command,spec_file=str(path))
        write_json(folder/(family+'.launch.json'),spec);os.chmod(folder/(family+'.launch.json'),0o600)
        deadline=time.monotonic()+180
        while time.monotonic()<deadline:
            if child.poll() is not None:raise RuntimeError('Service exited: '+family)
            if Path(spec['socket']).exists():
                try:
                    rpc(spec, dict(action='health'), timeout=3)
                    if managed:
                        spec['_process'] = child
                    return spec
                except OSError:pass
            time.sleep(.25)
        raise RuntimeError('Service startup timed out: '+family)
    except BaseException:
        stop_started_child(child)
        raise

def stop_started_child(child):
    release_controller_pipe(child)
    if child.poll() is not None:
        return
    child.terminate()
    try:
        child.wait(timeout=5)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait()

def stop_owned(specs):
    import signal
    for spec in specs:
        try:
            actual=[value.decode() for value in (Path('/proc')/str(spec['pid'])/'cmdline').read_bytes().split(b'\0') if value]
            if actual!=spec.get('command'):raise FrozenCodeChanged('Service PID no longer belongs to its launch')
            os.kill(spec['pid'],signal.SIGTERM)
        except (FileNotFoundError,ProcessLookupError):continue

def probe_request(run,config,plan):
    from harnessad.core.data import public_sample
    rows={r['id']:r for b in plan['rounds'] for r in b['manifest']['rows']}
    for p in sorted((run/'iterations').glob('*/live_stream/episodes/*/identity.json')):
        identity=read_json(p);key=identity.get('sample',{}).get('id') if isinstance(identity.get('sample'),dict) else None
        key=next((k for k in rows if digest(k)[:24]==p.parent.name),key)
        if key not in rows:continue
        with JsonStore(p.parent/'episode.json', readonly=True) as db:
            state=json.loads(db.select('state', ('value',)).fetchone()[0])
        if not state.get('online_category'):continue
        context=dict(store=config['online_reference_bank']['store'],snapshot=state['online_snapshot'],
            task_snapshot=state['online_snapshot'],category=state['online_category'])
        row=public_sample(rows[key]);request=dict(model_id='anomalydino_online',image=row['image'],sample=row,
            online_context=context,source=row['source'],dataset_isolation=config.get('dataset_isolation',{}))
        try:bound_context(config,request,run)
        except ValueError:continue
        return request
    raise ValueError('No independent online reference probe is available')

def verify_plan(path,run):
    plan=read_json(path)
    if plan['run']!=str(run):raise ValueError('Service process plan belongs to another run')
    for family,spec in plan['workers'].items():
        health=rpc(spec,dict(action='health'),timeout=5)
        if health['pid']!=spec['pid'] or health['family']!=family or health['gpu']!=plan['placement'][family] or health['gpu_uuid']!=spec['gpu_uuid']:raise ValueError('Resident process changed')
    return plan

def stop_plan(path):
    value=read_json(path)
    stop_owned(list(value['workers'].values())+([value['cache_service']] if value.get('cache_service') else []))
    return dict(status='stopped',execution=str(Path(path).resolve()))

def main(argv=None):
    parser=argparse.ArgumentParser('Resident detector service');parser.add_argument('command',choices=['serve','stop'])
    parser.add_argument('--execution');parser.add_argument('--spec')
    args=parser.parse_args(argv)
    if args.command=='serve':return serve(args.spec)
    result=stop_plan(args.execution)
    if result is not None:print(json.dumps(result,ensure_ascii=False))
    return result

if __name__ == '__main__':
    main()
