from pathlib import Path
import json
from contextvars import ContextVar
from contextlib import contextmanager, nullcontext
import subprocess
import tempfile
import numpy as np
from harnessad.core.common import ROOT, executable_path, resolve, sha, write_json, encoded
from harnessad.core.managed_runtime import managed, worker_env
from harnessad.layout import module_command
from harnessad.models.serving.lifecycle import worker_options

CATEGORY=ContextVar('dino_reference_category',default=None)

@contextmanager
def category_scope(category_id):
    token=CATEGORY.set(category_id)
    try:yield
    finally:CATEGORY.reset(token)

def extract(asset,images):
    from harnessad.models.detectors import feature_service
    provider=feature_service()
    if provider is not None:return provider(asset,images)
    return extract_local(asset,images)

def extract_local(asset,images):
    from harnessad.models.detectors import device_lock
    from harnessad.models.serving.managed_jobs import feature_job

    folder = feature_job(asset) if managed() else None
    work = nullcontext(folder) if folder else tempfile.TemporaryDirectory(prefix='online-dino-extract-')
    with work as tmp:
        tmp=Path(tmp);request=tmp/'request.json';output=tmp/'features.npz'
        if not output.is_file():
            write_json(request,dict(asset=asset,images=[str(Path(p).resolve()) for p in images]))
            with device_lock(asset), worker_options(worker_env(), managed()) as launch:
                result=subprocess.run(module_command('harnessad.models.worker','extract','--request',request,'--output',output,
                    python=executable_path(asset['python'])),cwd=ROOT,capture_output=True,text=True,
                    timeout=asset.get('timeout',900), **launch)
            if result.returncode:raise RuntimeError('DINO feature extraction failed: '+result.stderr[-1200:])
        return read_features(output)

def read_features(output):
    with np.load(output, allow_pickle=False) as values:
        return values['features'].copy(), json.loads(str(values['geometry']))

def worker(request,output):
    asset=request['asset']
    if asset.get('family')!='anomalydino':raise ValueError('Only the frozen DINO backbone extracts reference features')
    return extract_features(request,output)

def extract_features(request,output,*,model=None):
    asset=request['asset']
    from harnessad.models.worker import read_rgb
    if model is None:
        from harnessad.models.dino_backend import LocalDINOv2
        model=LocalDINOv2(str(resolve(asset['backbone'])),asset.get('device','cuda:0'))
    features=[];geometry=[];offset=0
    for image in request['images']:
        rgb=read_rgb(image);tensor,grid=model.prepare_image(rgb)
        value=np.asarray(model.extract_features(tensor),dtype='float32')
        if value.ndim!=2 or len(value)!=grid[0]*grid[1] or not np.isfinite(value).all():raise ValueError('Invalid DINO feature grid')
        norm=np.linalg.norm(value,axis=1,keepdims=True)
        if (norm<=0).any():raise ValueError('Zero feature cannot become a reference')
        value=value/norm;features.append(value)
        h,w=rgb.shape[:2];resized_h=448 if h<=w else int(448*h/w);resized_w=448 if w<=h else int(448*w/h)
        geometry.append(dict(input_shape=list(rgb.shape),tensor_shape=list(tensor.shape),grid=list(grid),offset=offset,count=len(value),
            resized_shape=[resized_h,resized_w],cropped_bottom_right=[resized_h-int(tensor.shape[-2]),resized_w-int(tensor.shape[-1])],
            token_to_input=[[14*w/resized_w,0,0],[0,14*h/resized_h,0],[0,0,1]],
            note='Short side 448; right/bottom truncated to multiples of 14. Coordinates refer to this clean crop.'))
        offset+=len(value)
    if not features:raise ValueError('No clean RGB regions')
    arrays = dict(features=np.concatenate(features), geometry=np.array(encoded(geometry)))
    if managed():
        from harnessad.models.serving.durable_rpc import write_npz
        write_npz(Path(output), **arrays)
    else:
        np.savez_compressed(output, **arrays)
