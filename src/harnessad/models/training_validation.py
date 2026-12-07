from harnessad.layout import module_command
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from PIL import Image
from harnessad.core.common import ROOT, digest, executable_path, immutable_json, read_json, resolve, sha
from harnessad.core.data import validate_image, category_keys
from harnessad.inspection.routing import FAMILIES

VERSION='regional_export_verification_v1'

def _validate_detector_asset(asset, expected=None):
    if not isinstance(asset,dict) or asset.get('family') not in FAMILIES:
        raise ValueError('Unsupported detector family')
    if expected is not None and asset['family']!=expected.get('family'):
        raise ValueError('Exported detector family differs from the training request')

def validation_rows(request, manifest):
    from harnessad.workflows.normal_regions import lineage_components
    fold=request['isolation'];groups=lineage_components(manifest)
    forbidden={groups[r['id']] for r in manifest['rows'] if r['source']==fold['excluded_source'] or
               r['split'] in ('acceptance','test')}
    forbidden.update(groups[r['sample_id']] for r in request['snapshot']['records'])
    rows=[r for r in manifest['rows'] if r['source'] in fold['allowed_sources'] and
          r['split']=='development' and groups[r['id']] not in forbidden and type(r.get('label')) is int and
          r['label'] in (0,1) and (not fold.get('category') or fold['category'].casefold() in category_keys(r))]
    selected=[]
    for source in sorted(fold['allowed_sources']):
        for label in (0,1):
            seen=set()
            for row in sorted(rows,key=lambda r:digest(r['id'])):
                if row['source']!=source or row['label']!=label or groups[row['id']] in seen:continue
                selected.append(row);seen.add(groups[row['id']])
                if len(seen)==8:break
    return selected

def _inputs(job):
    from harnessad.models.training import validate_training_request
    from harnessad.workflows.normal_regions import read_campaign
    job=Path(job).resolve();request=read_json(job/'request.json');validate_training_request(request)
    if 'isolation' not in request:raise ValueError('Export verification requires an explicit LOSO fold')
    asset=read_json(job/'asset.json')
    _validate_detector_asset(asset,request['asset'])
    _,_,manifest,_=read_campaign(request['isolation']['campaign'])
    return job,request,manifest,asset

def authorize_inference(asset, inference):
    _validate_detector_asset(asset)
    grant=inference['training_verification']
    if set(grant)!={'job','kind','sample_id','view_id','variant'} or grant['kind'] not in ('smoke','source_validation'):
        raise ValueError('Invalid training verification grant')
    job,request,manifest,exported=_inputs(grant['job'])
    if inference.get('verification_device')!=request['recipe'].get('device','cuda:0'):
        raise ValueError('Verification device must match the sealed training recipe')
    expected={'baseline':request['asset'],'candidate':exported}
    if grant['variant'] not in expected:
        raise ValueError('Verification asset is not the exact initialization/export')
    if grant['kind']=='smoke':
        ids={r['sample_id'] for r in request['snapshot']['records']}
        rows=[r for r in manifest['rows'] if r['id'] in ids]
    else:rows=validation_rows(request,manifest)
    row=next((r for r in rows if r['id']==grant['sample_id']),None)
    if row is None:raise ValueError('Verification cannot use target or unauthorized samples')
    view=next((v for v in [row]+row.get('views',[]) if v['id']==grant['view_id']),None)
    if view is None or Path(inference['image']).resolve()!=resolve(view['image']) or inference.get('source')!=row['source']:
        raise ValueError('Verification image/source differs from its sealed sample')
    validate_image(view)

def numerical_predict(job, asset, row, view, kind, variant):
    _validate_detector_asset(asset)
    from harnessad.models.detectors import device_lock
    grant=dict(job=str(job),kind=kind,sample_id=row['id'],view_id=view['id'],variant=variant)
    device=read_json(Path(job)/'request.json')['recipe'].get('device','cuda:0')
    inference=dict(asset=asset,image=str(resolve(view['image'])),source=row['source'],training_verification=grant,verification_device=device)
    authorize_inference(asset,inference)
    with device_lock(dict(asset,device=device)), tempfile.TemporaryDirectory(prefix='harness-export-check-') as directory:
        directory=Path(directory);path=directory/'request.json';result=directory/'result.npz'
        immutable_json(path,inference)
        command=module_command('harnessad.models.worker','infer', '--request', str(path), '--output', str(result), python=str(executable_path(asset['python'])))
        value=subprocess.run(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=asset.get('timeout',600))
        if value.returncode:raise RuntimeError('Export inference failed: '+value.stderr[-1500:])
        with np.load(result,allow_pickle=False) as data:
            heatmap=data['heatmap'].copy();valid=data['valid'].copy();score=float(data['score'])
    with Image.open(resolve(view['image'])) as image:shape=(image.height,image.width)
    if heatmap.shape!=shape or valid.shape!=shape or valid.dtype!=bool or not valid.any() or not np.isfinite(heatmap).all() or not np.isfinite(score):
        raise ValueError('Export must return finite, nonempty native-coordinate evidence')
    values=heatmap[valid]
    return dict(score=score,heatmap_min=float(values.min()),heatmap_max=float(values.max()),
                near_constant_heatmap=bool(np.ptp(values)<=1e-8),valid_pixels=int(valid.sum()))

def auc(rows):
    positive=[r['score'] for r in rows if r['label']==1];negative=[r['score'] for r in rows if r['label']==0]
    if not positive or not negative:return None
    return float(np.mean([(p>n)+.5*(p==n) for p in positive for n in negative]))

def verify_export(output):
    job,request,manifest,asset=_inputs(output)
    selected=validation_rows(request,manifest)
    smoke_view_id=request['snapshot']['records'][0].get('view_id',request['snapshot']['records'][0]['sample_id'])
    smoke_row=next(r for r in manifest['rows'] if r['id']==request['snapshot']['records'][0]['sample_id'])
    smoke_view=next(v for v in [smoke_row]+smoke_row.get('views',[]) if v['id']==smoke_view_id)
    for row in [smoke_row]+selected:
        for view in [row]+row.get('views',[]):validate_image(view)
    binding=dict(version=VERSION,request=digest(request),asset=digest(asset),
                 validation_members=[r['id'] for r in selected],code=request['code_identity'])
    dest=job/'verification';dest.mkdir(parents=True,exist_ok=True)
    immutable_json(dest/'binding.json',binding)
    def predict(row,view,kind,variant):
        key=digest([binding,row['id'],view['id'],kind,variant]);path=dest/'observations'/(key+'.json')
        model=request['asset'] if variant=='baseline' else asset
        if path.exists():
            receipt=read_json(path)
            pass
            return receipt['result']
        result=numerical_predict(job,model,row,view,kind,variant)
        receipt=dict(binding=digest(binding),sample_id=row['id'],view_id=view['id'],variant=variant,kind=kind,result=result)
        immutable_json(path,dict(receipt,identity=digest(receipt)))
        return result
    smoke=predict(smoke_row,smoke_view,'smoke','candidate')
    comparison={}
    for variant in ('baseline','candidate'):
        values=[]
        for row in selected:
            predictions=[predict(row,view,'source_validation',variant) for view in [row]+row.get('views',[])]
            values.append(dict(sample_id=row['id'],source=row['source'],label=row['label'],
                               score=max(p['score'] for p in predictions),views=predictions))
        comparison[variant]=dict(records=values,by_source={source:dict(
            images=sum(r['source']==source for r in values),
            auroc=auc([r for r in values if r['source']==source])) for source in sorted({r['source'] for r in values})})
    warnings=[]
    if smoke['near_constant_heatmap']:warnings.append('near_constant_smoke_heatmap')
    candidate_scores=[r['score'] for r in comparison['candidate']['records']]
    if len(candidate_scores)>1 and np.ptp(candidate_scores)<=1e-8:warnings.append('near_constant_validation_scores')
    if not selected:warnings.append('source_validation_unavailable')
    if asset['family']=='anomalyvfm':warnings.append('experimental_normal_only_objective_requires_degeneracy_review')
    report=dict(binding=binding,status='technical_passed',smoke=smoke,comparison=comparison,
                comparison_status='complete' if selected else 'unavailable',warnings=warnings,
                authority='Source-only descriptive comparison; Evolution decides adoption; target labels never used')
    report['identity']=digest(report)
    immutable_json(job/'verification.json',report)
    return report
