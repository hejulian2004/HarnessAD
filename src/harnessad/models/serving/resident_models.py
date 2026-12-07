import gc
from pathlib import Path
import numpy as np
from PIL import Image
from harnessad.core.common import digest, read_json, resolve
from harnessad.core.managed_runtime import managed
from harnessad.models.worker import read_rgb
from harnessad.inspection.routing import FAMILIES

class ResidentModel:
    def __init__(self, family, cache_bytes=4*1024**3):
        if family not in FAMILIES:raise ValueError('Unsupported detector family')
        import torch
        torch.set_num_threads(4)
        if family == 'anomalydino':
            torch.backends.cuda.matmul.allow_tf32=False
            torch.backends.cudnn.allow_tf32=False
        self.family=family;self.cache_bytes=cache_bytes;self.key=None;self.model=None;self.loads=0

    def predict(self, asset, image):
        if self.family not in FAMILIES or asset.get('family') not in FAMILIES:
            raise ValueError('Unsupported detector family')
        if asset['family']!=self.family:raise ValueError('Worker family mismatch')
        import torch
        import torch.nn.functional as F
        device='cuda:0';rgb=read_rgb(image)
        key=tuple(asset.get(k) for k in ('family','checkpoint','backbone','bank_format'))
        if not managed():
            key = digest(asset) if self.family == 'anomalyvfm' else digest(
                {name: asset.get(name) for name in ('family', 'checkpoint', 'backbone', 'bank_format')})
        hit=key==self.key and self.model is not None
        if not hit:
            self.model=None;gc.collect();torch.cuda.empty_cache()
            if self.family=='anomalydino':
                if asset.get('bank_format') in ('harness_npz','online_normal_references_v1'):
                    from harnessad.models.dino_backend import LocalDINOv2
                    self.model=LocalDINOv2(str(resolve(asset['backbone'])),device)
                else:
                    from unified_runtime import ADetector
                    self.model=ADetector(str(resolve(asset['backbone'])),device)
                    self.model.search.gpu_budget=self.cache_bytes
                    self.model.search.cpu_budget=4*1024**3
            elif self.family=='anomalyvfm':
                from harnessad.models.vfm_backend import load_model
                self.model = load_model(asset).to(device).eval()
            else:raise ValueError('Unsupported resident family')
            self.key=key;self.loads+=1
        if self.family=='anomalydino':
            if asset.get('bank_format') in ('harness_npz','online_normal_references_v1'):
                tensor,grid=self.model.prepare_image(rgb)
                query=self.model.extract_features(tensor).astype('float32')
                query/=np.maximum(np.linalg.norm(query,axis=1,keepdims=True),1e-12)
                if asset.get('bank_format')=='online_normal_references_v1':
                    from harnessad.models.online_memory import nearest
                    nearest_values=nearest(query,asset['reference_shards'],asset.get('reference_block',2048))
                else:
                    with np.load(resolve(asset['bank']),allow_pickle=False) as bank:reference=bank['features']
                    nearest=np.full(len(query),np.inf,dtype='float32')
                    for start in range(0,len(reference),2048):nearest=np.minimum(nearest,1-(query@reference[start:start+2048].T).max(1))
                    nearest_values=nearest
                from harnessad.models.dino_backend import dists2map
                heatmap=dists2map(nearest_values.reshape(grid),rgb.shape)
                score=float(np.sort(nearest_values)[-max(1,len(nearest_values)//100):].mean())
            else:
                folder=resolve(asset['bank_dir']);metadata=read_json(folder/'metadata.json')
                score,heatmap,_=self.model.predict_many([rgb],folder,metadata)[0]
            valid=np.ones(rgb.shape[:2],bool)
        elif self.family=='anomalyvfm':
            resized=np.array(Image.fromarray(rgb).resize((768,768),Image.Resampling.BILINEAR))
            tensor=torch.from_numpy(resized.copy()).permute(2,0,1)[None].float().to(device)/255
            with torch.inference_mode(),torch.autocast(device_type='cuda',dtype=torch.bfloat16):score,logits,_=self.model(tensor)
            native=F.avg_pool2d(logits.float().sigmoid(),5,1,2)
            heatmap=F.interpolate(native,size=rgb.shape[:2],mode='bilinear',align_corners=False)[0,0].cpu().numpy()
            score=float(score.float().sigmoid()[0]);valid=np.ones(rgb.shape[:2],bool)
        return np.asarray(heatmap,'float32'),np.asarray(valid,bool),float(score),hit
