from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
import json
import os
from pathlib import Path
import queue
import socket
import subprocess
import tempfile
import threading
import time
import uuid
import numpy as np
from PIL import Image
from harnessad.core.common import ROOT, FrozenCodeChanged, digest, read_json, write_json, sha, resolve, executable_path
from harnessad.models.detectors import DetectorRegistry, audit_asset, online_asset
from harnessad.inspection.routing import applicability_error, require_family

PLACEMENT={'anomalydino':1,'anomalyvfm':3}

def validate_workers(workers):
    if not isinstance(workers,dict) or not workers:
        raise ValueError('Resident pool needs registered detector workers')
    for family,specs in workers.items():
        require_family(family)
        if not isinstance(specs,(list,tuple)) or not specs:
            raise ValueError('Resident family needs worker instances')
        for spec in specs:
            if not isinstance(spec,dict) or spec.get('family')!=family:
                raise ValueError('Resident worker family mismatch')
    return workers

def rpc(spec, request, timeout=900):
    require_family(spec.get('family'))
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout);sock.connect(spec['socket'])
        sock.sendall(json.dumps(dict(request,token=spec['token'])).encode()+b'\n')
        with sock.makefile('rb') as stream:value=json.loads(stream.readline(1024*1024))
    if value.get('status')!='ok':raise RuntimeError('Resident worker '+value.get('error','failure')+': '+value.get('message','')[:1000])
    return value

class FamilyPool:
    def __init__(self,specs):
        if not isinstance(specs,(list,tuple)) or not specs:
            raise ValueError('Resident family needs worker instances')
        family=require_family(specs[0].get('family'))
        validate_workers({family:specs})
        self.queue=queue.Queue();self.specs=specs
        for spec in specs:self.queue.put(spec)

    def predict(self,model_id,image,output,source=None,dataset_isolation=None):
        started=time.monotonic();spec=self.queue.get(timeout=1800)
        try:
            waited=time.monotonic()-started
            request=dict(model_id=model_id,image=str(image),output=str(output))
            if source is not None:
                request.update(source=source,dataset_isolation=dataset_isolation or {})
            result=rpc(spec,request)
            return dict(result,queue_seconds=waited)
        finally:self.queue.put(spec)

def stat_files(asset):
    return tuple((p,os.stat(resolve(p)).st_size,os.stat(resolve(p)).st_mtime_ns,os.stat(resolve(p)).st_ctime_ns,
                  os.stat(resolve(p)).st_ino) for p in sorted(asset.get('files',{})))

def record_execution_event(value,sample):
    from harnessad.transport.api_archive import _SCOPE
    scope=_SCOPE.get()
    if scope.get('agent')!='detection/inspection':return False
    if not any(scope.get(key) for key in ('root','stage_path','task_id')):return False
    if any(not isinstance(scope.get(key),str) or not scope[key] for key in ('root','stage_path','task_id')):
        raise FrozenCodeChanged('Detector execution lacks its current episode attribution')
    if not isinstance(sample, dict) or (scope.get('dataset') is not None and sample.get('source') != scope['dataset']):
        raise FrozenCodeChanged('Detector execution belongs to another task or episode')
    from harnessad.core.execution_events import append_execution_event
    append_execution_event(Path(scope['stage_path']), value, scope)
    return True

class PoolRegistry(DetectorRegistry):
    pools={};audit_cache={};audit_lock=threading.Lock();execution_identity=None

    def predict(self,model_id,image,sample):
        if model_id not in self.config['assets']:raise ValueError('Detector not explicitly configured')
        asset=online_asset(self.config,self.config['assets'][model_id],sample)
        if asset.get('mode')=='precomputed' or asset.get('bank_format')=='online_normal_references_v1':return super().predict(model_id,image,sample)
        error=applicability_error(asset,self.config,sample)
        if error:raise ValueError(error)
        signature=(digest(asset),stat_files(asset))
        with self.audit_lock:
            identity=self.audit_cache.get(signature)
            if identity is None:
                identity=audit_asset(asset,self.config,sample);self.audit_cache[signature]=identity
        with tempfile.TemporaryDirectory(prefix='harness-resident-') as directory:
            output=Path(directory)/'result.npz'
            if asset.get('provenance',{}).get('training_protocol')=='normal_region_loso_v1':
                runtime=self.pools[asset['family']].predict(model_id,image,output,source=sample['source'],
                    dataset_isolation=self.config.get('dataset_isolation',{}))
            else:
                runtime=self.pools[asset['family']].predict(model_id,image,output)
            with np.load(output,allow_pickle=False) as result:
                heatmap,valid,score=result['heatmap'].copy(),result['valid'].astype(bool),float(result['score'])
        with Image.open(image) as rgb:expected=(rgb.height,rgb.width)
        if heatmap.shape!=expected or valid.shape!=expected or not np.isfinite(heatmap).all() or not np.isfinite(score):
            raise ValueError('Detector must return finite native-coordinate evidence')
        record_execution_event(dict(runtime,model_id=model_id,asset_identity=identity,
            execution_identity=self.execution_identity),sample)
        return dict(heatmap=heatmap,valid=valid,image_score=score,asset_identity=identity,
            model_family=asset['family'],model_id=model_id,provenance=asset['provenance'],calibrated_probability=None)

def install(plan):
    validate_workers(plan['workers'])
    from harnessad.models.detectors import configure_services
    from harnessad.models.online_features import extract_local
    class BoundPoolRegistry(PoolRegistry):
        pass
    BoundPoolRegistry.pools={family:FamilyPool(specs) for family,specs in plan['workers'].items()}
    BoundPoolRegistry.execution_identity=plan['identity'];BoundPoolRegistry.audit_cache={}
    configure_services(BoundPoolRegistry,extract_local)
    return BoundPoolRegistry

def stop_workers(plan):
    import signal
    for specs in plan.get('workers',{}).values():
        for spec in specs:
            pid=spec.get('pid')
            try:
                proc=Path('/proc')/str(pid)
                args=proc.joinpath('cmdline').read_bytes().decode().strip('\0').split('\0')
                if ('harnessad.models.serving.detector_service' in args and str(Path(__file__).resolve().parents[2]/'run.py') in args and spec['spec_file'] in args):
                    os.kill(pid,signal.SIGTERM)
            except (ProcessLookupError,FileNotFoundError):pass

def instance_limit(initial_free,total,peak_reserved,parallelism=14):
    reserve=max(2*1024**3,int(total*.10))
    per_instance=max(1,peak_reserved+512*1024**2)
    return max(1,min(parallelism,int((initial_free-reserve)//per_instance)))

def choose_fastest(records):
    passed=[r for r in records if r.get('passed')]
    if not passed:raise ValueError('No stable resident instance configuration')
    return max(passed,key=lambda r:(r['images_per_second'],-r['instances']))
