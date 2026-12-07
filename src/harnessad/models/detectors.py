from harnessad.layout import module_command
import subprocess
import tempfile
from contextlib import contextmanager, nullcontext
from pathlib import Path
import numpy as np
from PIL import Image
from harnessad.core.common import ROOT, contained, digest, read_json, resolve, sha, write_json, executable_path
from harnessad.core.data import category_keys, pixel_hash
from harnessad.core.managed_runtime import managed, worker_env
from harnessad.inspection.routing import FAMILIES, applicability_error
from harnessad.models.serving.lifecycle import worker_options

_SERVICE_REGISTRY = None
_SERVICE_EXTRACTOR = None
_SERVICE_OWNER = None

def configure_services(registry_factory=None,feature_extractor=None):
    import threading
    global _SERVICE_REGISTRY, _SERVICE_EXTRACTOR, _SERVICE_OWNER
    owner=threading.get_ident()
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError('Numerical services must be configured by the host main thread')
    if _SERVICE_OWNER not in (None,owner):raise RuntimeError('Numerical services belong to another host')
    if (registry_factory is None)!=(feature_extractor is None):
        raise ValueError('Detector and feature services must be registered together')
    if registry_factory is not None and (not callable(registry_factory) or not callable(feature_extractor)):
        raise TypeError('Numerical services must be callable')
    _SERVICE_REGISTRY=registry_factory;_SERVICE_EXTRACTOR=feature_extractor
    _SERVICE_OWNER=owner if registry_factory is not None else None

def feature_service():
    return _SERVICE_EXTRACTOR

@contextmanager
def device_lock(asset):
    device=str(asset.get('device','cuda:0'))
    if not device.startswith('cuda'):
        yield
        return
    import fcntl
    import os
    from tempfile import gettempdir
    folder = Path(gettempdir()) / f'harnessad-gpu-{os.getuid()}'
    folder.mkdir(mode=0o700, exist_ok=True)
    key='cuda:0' if device=='cuda' else device
    with (folder/(digest(key)+'.lock')).open('a') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX)
        try:yield
        finally:fcntl.flock(stream,fcntl.LOCK_UN)

def audit_asset(asset, config, sample):
    error=applicability_error(asset,config,sample)
    if error: raise ValueError(error)
    if managed():
        return str(asset.get('checkpoint', asset.get('backbone', asset['family'])))
    if not asset.get('files'):
        raise ValueError('Asset must pin model and code files')
    return digest(asset)

class DetectorRegistry:
    def __new__(cls,*args,**kwargs):
        if cls is DetectorRegistry and _SERVICE_REGISTRY is not None:
            return _SERVICE_REGISTRY(*args,**kwargs)
        return super().__new__(cls)

    def __init__(self, config):
        self.config = config

    def predict(self, model_id, image, sample):
        if model_id not in self.config['assets']:
            raise ValueError('Detector not explicitly configured')
        asset = online_asset(self.config,self.config['assets'][model_id],sample)
        identity = audit_asset(asset,self.config,sample)
        if asset.get('mode') == 'precomputed':
            item = asset['receipts'].get(sample['id'])
            if not item:
                raise ValueError('No precomputed evidence for this sample')
            if not managed():
                with Image.open(image) as source_image:
                    actual_pixels = pixel_hash(np.array(source_image.convert('RGB')))
            pass
            receipt = read_json(resolve(item['receipt']))
            pass
            pass
            path = contained(resolve(item['receipt']).parent,item.get('map_file','native_map.npy'))
            pass
            heatmap = np.load(path,allow_pickle=False)
            valid = np.ones(heatmap.shape,bool)
            score = receipt['image_score']
        else:
            if managed() and '_managed_task_number' in self.config:
                from harnessad.models.serving.managed_jobs import detector_job
                revision = self.config.get('_online_task', {}).get('snapshot', {}).get('revision', 0)
                work = nullcontext(detector_job(self.config, model_id, image, revision))
            else:
                work = tempfile.TemporaryDirectory(prefix='harness-detector-')
            with work as directory:
                request, output = Path(directory)/'request.json',Path(directory)/'result.npz'
                if not output.is_file():
                    write_json(request, dict(asset=asset,image=str(Path(image).resolve()), source=sample['source'],
                                             dataset_isolation=self.config.get('dataset_isolation', {})))
                    with device_lock(asset), worker_options(worker_env(), managed()) as launch:
                        completed = subprocess.run(module_command('harnessad.models.worker','infer', '--request', str(request), '--output', str(output), python=str(executable_path(asset['python']))),cwd=ROOT,
                                      stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=asset.get('timeout',600), **launch)
                    if completed.returncode:
                        raise RuntimeError('Detector worker failed: ' + completed.stderr[-1500:])
                with np.load(output,allow_pickle=False) as result:
                    heatmap,valid,score = result['heatmap'].copy(),result['valid'].astype(bool),float(result['score'])
        with Image.open(image) as rgb:
            expected = (rgb.height,rgb.width)
        if heatmap.shape != expected or valid.shape != expected or not np.isfinite(heatmap).all() or not np.isfinite(score):
            raise ValueError('Detector must return finite native-coordinate evidence')
        return dict(heatmap=heatmap,valid=valid,image_score=float(score),asset_identity=identity,
                    model_family=asset['family'],model_id=model_id,provenance=asset['provenance'],
                    calibrated_probability=None)

def online_asset(config,asset,sample):
    if asset.get('bank_format')!='online_normal_references_v1':return asset
    from copy import deepcopy
    from harnessad.models.online_memory import ReferenceStore,backbone_identity,lineage
    context=config.get('_online_task')
    if not context:raise ValueError('Select a visual category before querying DINO')
    store=ReferenceStore(context['store'],backbone_identity(asset))
    refs=store.references(context['snapshot'],context['category']['id'],lineage(sample))
    if not refs:raise ValueError('AnomalyDINO unavailable: empty or self-only category bank')
    value=deepcopy(asset);value.update(reference_shards=refs,memory_snapshot=context['snapshot'],category_id=context['category']['id'],
        task_memory_snapshot=context.get('task_snapshot',context['snapshot']),
        reference_block=config['online_reference_bank'].get('reference_block',2048))
    value['provenance']=dict(value.get('provenance',{}),online_predicted_normal=True,reference_count=sum(r['count'] for r in refs))
    return value
