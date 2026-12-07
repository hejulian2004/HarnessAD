from harnessad.layout import module_command
import json
import subprocess
from pathlib import Path
import numpy as np
from PIL import Image
from harnessad.core.common import ROOT, digest, immutable_json, read_json, resolve, sha, source_identity, write_json
from harnessad.core.data import audit_regions, region_source, validate_image
from harnessad.models.detectors import audit_asset
from harnessad.inspection.routing import require_family

def snapshot_regions(records, manifest, output):
    seen, result = set(), []
    for item in records:
        row = region_source(item, manifest)
        if row['split'] != 'train':
            raise ValueError('Training snapshot contains unauthorized data')
        validate_image(row)
        if item['status'] != 'candidate':
            raise ValueError('Region source identity changed or candidate rejected')
        pass
        pixels = np.load(item['usable_mask'],allow_pickle=False)
        if pixels.dtype != bool or not pixels.any():
            raise ValueError('Region must have a nonempty boolean validity mask')
        key = (row['pixel_sha256'],item['mask_sha256'])
        if key not in seen:
            result.append(item); seen.add(key)
    if not result:
        raise ValueError('No usable training regions')
    quality = audit_regions(result,manifest)
    if quality['contamination'] is None or quality['contamination'] > .005:
        raise ValueError('Region batch exceeds 0.5% annotated anomaly contamination')
    for detail in quality['details']:
        if detail['contaminated_pixels']/max(detail['selected_pixels'],1) > .005:
            raise ValueError('An individual region exceeds contamination gate')
    snapshot = dict(version=1,manifest_identity=manifest['identity'],records=result,quality=quality)
    snapshot['identity'] = digest(snapshot)
    immutable_json(output,snapshot)
    return snapshot

def train_detector(config, manifest, records, model_id, output, launch=False, isolation=None):
    if model_id not in config['assets']:
        raise ValueError('Select an explicit base detector asset')
    output = Path(output).resolve()
    asset = config['assets'][model_id]
    require_family(asset.get('family'))
    if (config.get('dataset_isolation', {}).get('mode') == 'loso' or
            config.get('training', {}).get('isolation_mode') == 'normal_region_loso_v1') and isolation is None:
        raise ValueError('LOSO training requires the global collection seal and an explicit fold')
    if isolation is not None:
        from harnessad.workflows.normal_regions import validate_training_fold
        validate_training_fold(isolation, records, asset)
    else:
        for record in records:
            audit_asset(asset,config,region_source(record, manifest))
    recipe = training_recipe(config, isolation)
    snapshot = snapshot_regions(records,manifest,output/'snapshot.json')
    categories = {region_source(r, manifest).get('canonical_category', r['category']) for r in records}
    if asset['family']=='anomalydino' and len(categories)!=1:
        raise ValueError('A normal reference bank must be scoped to exactly one category')
    request = dict(asset=asset,snapshot=snapshot,recipe=recipe,protocol=config['protocol'],
                   target_categories=config['target_categories'],code_identity=source_identity())
    if isolation is not None:
        if recipe['feature_mode'] != 'clean_crop':
            raise ValueError('LOSO regional training requires clean crops; masked full-image features are not isolated')
        request['isolation'] = isolation
        request['identity'] = digest(request)
    immutable_json(output/'request.json',request)
    from harnessad.core.common import executable_path
    command = module_command('harnessad.models.worker','train', '--request', str(output / 'request.json'), '--output', str(output), python=str(executable_path(asset['python'])))
    job = dict(status='prepared',command=command,snapshot=snapshot['identity'],family=asset['family'])
    if launch:
        if (output/'launch.json').exists():
            raise ValueError('Job already launched; use its receipt, do not duplicate GPU work')
        log = (output/'worker.log').open('ab')
        try:
            process = subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        finally:
            log.close()
        job.update(status='launched',pid=process.pid)
        immutable_json(output/'launch.json',job)
    write_json(output/'job.json',job)
    return job

def training_recipe(config, isolation=None):
    recipe = dict(config['training'])
    policy = read_json(resolve(config['policy_dir'])/'skills.json')
    recipe.update(policy.get('training_recipe', {}))
    recipe.setdefault('feature_mode', 'clean_crop')
    recipe.setdefault('crop_size', 128)
    recipe.setdefault('seed',42)
    recipe.setdefault('checkpoint_interval',25)
    recipe.setdefault('post_training_validation',1)
    recipe.setdefault('sampling','balanced_source_category_object_crop_v1')
    from harnessad.models.training_state import validate_recipe
    validate_recipe(recipe)
    if isolation is not None:
        recipe.setdefault('selection_sources', [])
        recipe.setdefault('target_labels_used_for_checkpoint_selection', False)
        selected = recipe['selection_sources']
        if (not isinstance(selected, list) or any(not isinstance(s, str) for s in selected) or
                set(selected)-set(isolation['allowed_sources']) or
                recipe['target_labels_used_for_checkpoint_selection'] is not False):
            raise ValueError('Training recipe uses target labels or excluded selection sources')
        if recipe['feature_mode'] != 'clean_crop':
            raise ValueError('LOSO regional training requires clean crops')
    return recipe

def clean_crop_boxes(usable, size=128, maximum=8):
    result = []
    for width in sorted({size,max(16,size//2),max(16,size//4)},reverse=True):
        for y in range(0,usable.shape[0]-width+1,width):
            for x in range(0,usable.shape[1]-width+1,width):
                if usable[y:y+width,x:x+width].all():
                    result.append([x, y, x+width, y+width])
                    if len(result) >= maximum:
                        return result
        if result:
            return result
    return result

def clean_crops(rgb, usable, size=128, maximum=8):
    return [rgb[y1:y2,x1:x2] for x1,y1,x2,y2 in clean_crop_boxes(usable,size,maximum)]

def valid_feature_cells(usable, grid, resized_hw, patch_size=14):
    h,w = usable.shape
    rh,rw = resized_hw
    y1 = np.floor(np.arange(grid[0])*patch_size*h/rh).astype(int)
    y2 = np.ceil((np.arange(grid[0])+1)*patch_size*h/rh).astype(int).clip(0,h)
    x1 = np.floor(np.arange(grid[1])*patch_size*w/rw).astype(int)
    x2 = np.ceil((np.arange(grid[1])+1)*patch_size*w/rw).astype(int).clip(0,w)
    integral = np.pad((~usable).astype('int64'),((1,0),(1,0))).cumsum(0).cumsum(1)
    count = integral[y2[:,None],x2]-integral[y1[:,None],x2]-integral[y2[:,None],x1]+integral[y1[:,None],x1]
    return count==0

def validate_training_request(request):
    require_family(request.get('asset', {}).get('family'))
    if ('identity' in request or request.get('recipe', {}).get('isolation_mode') == 'normal_region_loso_v1') and 'isolation' not in request:
        raise ValueError('LOSO training request is missing its global collection seal/fold')
    from harnessad.models.training_state import validate_recipe
    validate_recipe(request['recipe'])
    pass
    snapshot = request['snapshot']
    pass
    if 'isolation' in request:
        from harnessad.workflows.normal_regions import checked, read_campaign, validate_training_fold
        checked(request)
        if request['recipe'].get('feature_mode') != 'clean_crop':
            raise ValueError('LOSO training requires clean crops')
        manifest = validate_training_fold(request['isolation'], snapshot['records'], request['asset'])
        _, _, _, config = read_campaign(request['isolation']['campaign'])
        if request['recipe'] != training_recipe(config, request['isolation']):
            raise ValueError('Training recipe changed after collection was frozen')
        pass
        quality = audit_regions(snapshot['records'], manifest)
        if quality != snapshot['quality'] or quality['contamination'] is None or quality['contamination'] > .005:
            raise ValueError('Training quality audit changed or failed')
        if any(d['contaminated_pixels']/max(1, d['selected_pixels']) > .005 for d in quality['details']):
            raise ValueError('Training individual-region quality audit failed')
    else:
        for row in snapshot['records']:
            audit_asset(request['asset'], request, row)

def train_worker(request, output, resume=False):
    require_family(request.get('asset', {}).get('family'))
    from harnessad.models.training_state import worker_lock
    output=Path(output)
    with worker_lock(output):
        if (output/'status.json').exists() and read_json(output/'status.json').get('status')=='complete':
            raise ValueError('Training already completed; reuse its export and verification receipts')
        return _train_worker(request,output,resume)

def _train_worker(request, output, resume=False):
    require_family(request.get('asset', {}).get('family'))
    output.mkdir(parents=True,exist_ok=True)
    try:
        import os
        validate_training_request(request)
        from harnessad.models.training_state import (validate_recipe, BalancedSampler, Checkpoints,
            atomic_torch_save, random_state, restore_random, termination_flag, TrainingInterrupted, begin_attempt)
        validate_recipe(request['recipe'])
        checkpoints=Checkpoints(output,request)
        saved=checkpoints.load() if resume else None
        if not resume and checkpoints.pointer.exists():
            raise ValueError('An existing training checkpoint requires explicit --resume')
        attempt=begin_attempt(output,request,resume)
        import torch
        import torch.nn.functional as F
        from harnessad.models.worker import source_paths, read_rgb
        source_paths()
        write_json(output/'status.json',dict(status='starting',pid=os.getpid()))
        snapshot,asset,recipe = request['snapshot'],request['asset'],request['recipe']
        device = recipe.get('device','cuda:0')
        import random
        seed=recipe.get('seed',42)
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed); rng = np.random.default_rng(seed)
        rows, crop_origins = [], []
        for record in snapshot['records']:
            pass
            rgb = read_rgb(record['image'])
            usable = np.load(record['usable_mask'],allow_pickle=False)
            if usable.shape != rgb.shape[:2]:
                raise ValueError('Training region shape mismatch')
            if recipe['feature_mode']=='clean_crop':
                for box in clean_crop_boxes(usable,recipe['crop_size']):
                    x1,y1,x2,y2=box
                    crop=rgb[y1:y2,x1:x2]
                    rows.append((crop,np.ones(crop.shape[:2],bool)))
                    crop_origins.append(dict(sample_id=record['sample_id'],view_id=record.get('view_id',record['sample_id']),
                        region_id=record['id'],source=record['source'],object_id=record['object_id'],
                        image_sha256=record['image_sha256'],category=record['category'],box=box))
            else:
                rows.append((rgb,usable))
                crop_origins.append(dict(sample_id=record['sample_id'],region_id=record['id'],
                                         source=record['source'],object_id=record['object_id'],category=record['category'],box=[0,0,rgb.shape[1],rgb.shape[0]]))
        if not rows:
            raise ValueError('No entirely usable crops; retain data as rejected for this recipe')
        immutable_json(output/'training_crops.json',crop_origins)
        family = asset['family']
        if family == 'anomalydino':
            from anomalydino_model import LocalDINOv2
            model = LocalDINOv2(str(resolve(asset['backbone'])),device)
            features, origins = [], []
            blocks=list(saved.get('feature_blocks',[])) if saved else []
            start=saved['step'] if saved else 0
            if saved and (saved.get('kind')!='reference_bank' or start!=len(blocks) or start>len(rows)):
                raise ValueError('Invalid reference-bank resume state')
            for block in blocks:
                path=output/block['file']
                if not path.resolve().is_relative_to((output / 'feature_blocks').resolve()):
                    raise ValueError('Reference feature block changed')
                value=np.load(path,allow_pickle=False)
                if len(value):
                    features.append(value);origins.extend([block['index']]*len(value))
            with termination_flag() as stop:
                for index in range(start,len(rows)):
                    rgb,usable=rows[index]
                    tensor,grid = model.prepare_image(rgb)
                    h,w = rgb.shape[:2]
                    resized = (448, int(448*w/h)) if h <= w else (int(448*h/w),448)
                    valid_tokens = valid_feature_cells(usable,grid,resized).ravel()
                    value = model.extract_features(tensor)[valid_tokens].astype('float32')
                    if not np.isfinite(value).all():raise FloatingPointError('Nonfinite reference features')
                    if len(value):
                        value /= np.maximum(np.linalg.norm(value,axis=1,keepdims=True),1e-12)
                        features.append(value);origins.extend([index]*len(value))
                    block_path=output/'feature_blocks'/(str(index)+'.npy')
                    block_path.parent.mkdir(parents=True,exist_ok=True)
                    temporary=block_path.with_suffix('.staging')
                    with temporary.open('wb') as stream:
                        np.save(stream,value,allow_pickle=False);stream.flush();os.fsync(stream.fileno())
                    os.replace(temporary,block_path)
                    blocks.append(dict(file=str(block_path.relative_to(output)),sha256=sha(block_path),index=index))
                    checkpoints.save(index+1,kind='reference_bank',feature_blocks=blocks)
                    write_json(output/'status.json',dict(status='training',pid=os.getpid(),step=index+1,steps=len(rows),attempt=attempt['id']))
                    if stop['requested']:raise TrainingInterrupted('Reference extraction saved; explicit resume required')
            if not features:
                raise ValueError('No valid reference features')
            features = np.concatenate(features)
            from harnessad.models.training_state import balanced_reference_indices
            indices=balanced_reference_indices(origins,crop_origins,min(len(features),recipe['capacity']),seed)
            selected_origins=[crop_origins[origins[i]] for i in indices]
            from collections import Counter
            write_json(output/'sampling_coverage.json',dict(unit='reference_token',
                selected_tokens=len(indices),by_source=dict(Counter(r['source'] for r in selected_origins)),
                by_object=[dict(source=s,category=c,object_id=o,updates=n) for (s,c,o),n in sorted(Counter(
                    (r['source'],r['category'],r['object_id']) for r in selected_origins).items())]))
            bank = output/'bank.npz'
            temporary=bank.with_suffix('.staging')
            with temporary.open('wb') as stream:
                np.savez_compressed(stream,features=features[indices],origins=np.array(origins)[indices])
                stream.flush();os.fsync(stream.fileno())
            os.replace(temporary,bank)
            category = request.get('isolation', {}).get('category') or snapshot['records'][0]['category']
            exported = dict(asset,bank_format='harness_npz',bank=str(bank),category=category)
            exported.pop('bank_dir',None)
            exported['files'] = dict(asset['files'],**{str(bank):sha(bank)})
        else:
            from train_anomalyvfm_v3 import create_model
            model = create_model().to(device)
            state = torch.load(resolve(asset['checkpoint']),map_location='cpu',weights_only=False)
            for name,key in (('backbone','model_state_dict'),('decoder','decoder_state_dict'),('predictor','predictor_state_dict')):
                getattr(model,name).load_state_dict(state[key],strict=True)
            model.train()
            trainable=[p for p in model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(trainable,lr=recipe['learning_rate'])
            sampler=BalancedSampler(crop_origins,seed)
            start=0
            if saved:
                if saved.get('kind')!='optimizer' or not 0<=saved['step']<=recipe['steps']:
                    raise ValueError('Invalid optimizer checkpoint')
                model.load_state_dict(saved['model'],strict=True)
                optimizer.load_state_dict(saved['optimizer']);sampler.load_state_dict(saved['sampler'])
                restore_random(saved['random']);start=saved['step']
            def save(step):
                checkpoints.save(step,kind='optimizer',model=model.state_dict(),optimizer=optimizer.state_dict(),
                    sampler=sampler.state_dict(),random=random_state(device))
            if not saved:save(0)
            with termination_flag() as stop:
                for step in range(start,recipe['steps']):
                    crop_index=sampler.next()
                    rgb,usable = rows[crop_index]
                    size = 768
                    value = np.array(Image.fromarray(rgb).resize((size,size),Image.Resampling.BILINEAR))
                    image = torch.from_numpy(value.copy()).permute(2,0,1)[None].float().to(device)/255
                    invalid = torch.from_numpy((~usable).copy()).float().to(device)[None,None]
                    optimizer.zero_grad(set_to_none=True)
                    _,logits,_ = model(image)
                    valid = 1-F.adaptive_max_pool2d(invalid,logits.shape[-2:])
                    if valid.sum()==0: raise ValueError('No valid mask-loss locations')
                    loss = (F.binary_cross_entropy_with_logits(logits,torch.zeros_like(logits),reduction='none')*valid).sum()/valid.sum()
                    if not torch.isfinite(loss): raise FloatingPointError('Nonfinite regional loss')
                    loss.backward()
                    if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in trainable):
                        raise FloatingPointError('Nonfinite regional gradient')
                    optimizer.step()
                    if any(not torch.isfinite(p).all() for p in trainable):
                        raise FloatingPointError('Nonfinite regional parameters')
                    if (step+1)%recipe.get('checkpoint_interval',25)==0 or step+1==recipe['steps'] or stop['requested']:
                        save(step+1)
                    write_json(output/'status.json',dict(status='training',pid=os.getpid(),step=step+1,steps=recipe['steps'],
                        loss=float(loss.detach()),gradient_finite=True,coverage=sampler.coverage(),attempt=attempt['id']))
                    if stop['requested']:raise TrainingInterrupted('Training saved; explicit resume required')
            write_json(output/'sampling_coverage.json',sampler.coverage())
            checkpoint = output/'model.pt'
            atomic_torch_save(dict(model_state_dict=model.backbone.state_dict(),decoder_state_dict=model.decoder.state_dict(),
                            predictor_state_dict=model.predictor.state_dict()),checkpoint)
            exported = dict(asset,checkpoint=str(checkpoint),format='project')
            exported['files'] = dict(asset['files'],**{str(checkpoint):sha(checkpoint)})
        provenance = dict(asset['provenance'])
        provenance['trained_categories'] = sorted(set(provenance.get('trained_categories',[])) |
                                                  {r['category'] for r in snapshot['records']})
        if family=='anomalydino':
            provenance['reference_categories'] = sorted(set(provenance.get('reference_categories',[])) |
                                                        {r['category'] for r in snapshot['records']})
        provenance.update(region_snapshot=snapshot['identity'],recipe=recipe,
                          training_objective='harness regional-normal experiment; not an author recipe')
        if 'isolation' in request:
            fold = request['isolation']
            trained = sorted({r['source'] for r in snapshot['records']})
            provenance.update(training_protocol='normal_region_loso_v1', excluded_source=fold['excluded_source'],
                allowed_training_sources=fold['allowed_sources'],
                trained_sources=sorted(set(provenance['trained_sources']) | set(trained)),
                selection_sources=sorted(set(provenance['selection_sources']) | set(recipe['selection_sources'])),
                reference_sources=sorted(set(provenance['reference_sources']) | (set(trained) if family=='anomalydino' else set())),
                target_labels_used_for_checkpoint_selection=False,
                training_fold_identity=fold['identity'], collection_seal_identity=fold['collection_seal_identity'],
                initialization_identity=fold['initialization_identity'])
            exported['allowed_sources'] = [fold['excluded_source']]
        exported['provenance'] = provenance
        exported['device'] = device
        exported['files'][str(output/'training_crops.json')] = sha(output/'training_crops.json')
        exported.pop('mode',None)
        exported.pop('receipts',None)
        write_json(output/'asset.json',exported)
        write_json(output/'status.json',dict(status='complete',snapshot=snapshot['identity'],asset=str(output/'asset.json'),attempt=attempt['id']))
        immutable_json(output/'attempts'/(attempt['id']+'_result.json'),read_json(output/'status.json'))
    except Exception as exc:
        status='interrupted' if type(exc).__name__=='TrainingInterrupted' else 'failed'
        write_json(output/'status.json',dict(status=status,error=type(exc).__name__,message=str(exc)))
        if 'attempt' in locals():immutable_json(output/'attempts'/(attempt['id']+'_result.json'),read_json(output/'status.json'))
        raise
