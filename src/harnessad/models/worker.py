import argparse
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from harnessad.core.common import ROOT, read_json, resolve
from harnessad.core.managed_runtime import managed
from harnessad.inspection.routing import FAMILIES

def source_paths():
    for directory in ('scripts','scripts/training','scripts/evaluation'):
        sys.path.insert(0,str(ROOT/directory))

def read_rgb(path):
    with Image.open(path) as image:
        return np.array(image.convert('RGB'))

def infer(request, output):
    if request.get('asset', {}).get('family') not in FAMILIES:
        raise ValueError('Unsupported detector family')
    from harnessad.workflows.normal_regions import validate_inference_request
    validate_inference_request(request['asset'], request)
    import torch
    import torch.nn.functional as F
    asset = request['asset']; family = asset['family']; device = request.get('verification_device',asset.get('device','cuda:0'))
    rgb = read_rgb(request['image'])
    if family == 'anomalydino':
        if asset.get('bank_format') in ('harness_npz','online_normal_references_v1'):
            from harnessad.models.dino_backend import LocalDINOv2
            model = LocalDINOv2(str(resolve(asset['backbone'])),device)
            tensor,grid = model.prepare_image(rgb)
            query = model.extract_features(tensor).astype('float32')
            query /= np.maximum(np.linalg.norm(query,axis=1,keepdims=True),1e-12)
            if asset.get('bank_format')=='online_normal_references_v1':
                from harnessad.models.online_memory import nearest
                nearest_values=nearest(query,asset['reference_shards'],asset.get('reference_block',2048))
            else:
                with np.load(resolve(asset['bank']),allow_pickle=False) as bank:
                    reference = bank['features']
                nearest = np.full(len(query),np.inf,dtype='float32')
                for start in range(0,len(reference),2048):
                    nearest = np.minimum(nearest,1-(query @ reference[start:start+2048].T).max(1))
                nearest_values=nearest
            from harnessad.models.dino_backend import dists2map
            heatmap = dists2map(nearest_values.reshape(grid),rgb.shape)
            score = float(np.sort(nearest_values)[-max(1,len(nearest_values)//100):].mean())
            valid = np.ones(rgb.shape[:2],bool)
        else:
            from unified_runtime import ADetector
            folder = resolve(asset['bank_dir'])
            metadata = read_json(folder/'metadata.json')
            score,heatmap,_ = ADetector(str(resolve(asset['backbone'])),device).predict_many([rgb],folder,metadata)[0]
            valid = np.ones(rgb.shape[:2],bool)
    elif family == 'anomalyvfm':
        from harnessad.models.vfm_backend import load_model
        model = load_model(asset).to(device).eval()
        image = np.array(Image.fromarray(rgb).resize((768,768),Image.Resampling.BILINEAR))
        tensor = torch.from_numpy(image.copy()).permute(2,0,1)[None].float().to(device)/255
        with torch.inference_mode(),torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=device.startswith('cuda')):
            score,logits,_ = model(tensor)
        native = F.avg_pool2d(logits.float().sigmoid(),5,1,2)
        heatmap = F.interpolate(native,size=rgb.shape[:2],mode='bilinear',align_corners=False)[0,0].cpu().numpy()
        score = float(score.float().sigmoid()[0]); valid = np.ones(rgb.shape[:2],bool)
    else:
        raise ValueError('Unknown model family')
    arrays = dict(heatmap=np.asarray(heatmap, 'float32'), valid=valid, score=np.array(score))
    if managed():
        from harnessad.models.serving.durable_rpc import write_npz
        write_npz(Path(output), **arrays)
    else:
        np.savez_compressed(output, **arrays)

if __name__ == '__main__':
    from harnessad.models.serving.lifecycle import watch_controller
    watch_controller()
    parser = argparse.ArgumentParser('Detector worker')
    parser.add_argument('operation',choices=['infer','train','extract'])
    parser.add_argument('--request',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--resume',action='store_true',help='Resume a verified regional training checkpoint')
    args = parser.parse_args()
    if args.resume and args.operation!='train':parser.error('--resume is only valid for training')
    if args.operation == 'extract':
        from harnessad.models.online_features import worker
        worker(read_json(args.request),args.output)
    elif args.operation == 'train':
        from harnessad.models.training import train_worker
        train_worker(read_json(args.request),Path(args.output),resume=args.resume)
    else:
        globals()[args.operation](read_json(args.request),args.output)
