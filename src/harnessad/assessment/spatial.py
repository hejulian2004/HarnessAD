from collections import defaultdict
from pathlib import Path
import json
from harnessad.core.json_store import JsonStore
import numpy as np
from PIL import Image
from scipy.stats import rankdata

from harnessad.core.common import sha
from harnessad.core.data import pixel_hash
from harnessad.workflows.planning import assert_complete, scores as classification_scores
from harnessad.inspection.geometry import root_box

def read_episode(folder):
    if not folder or not (Path(folder)/'episode.json').is_file():return {},{},[]
    folder=Path(folder).resolve()
    with JsonStore(folder/'episode.json', readonly=True) as db:
        resources={r['id']:r for (s,) in db.select('resources', ('value',)) for r in [json.loads(s)]}
        row=db.select('state', ('value',), where=lambda row: row['id']==1).fetchone()
        state=json.loads(row[0]) if row else {}
        events=[dict(kind=k,value=json.loads(s)) for k,s in db.select('events', ('kind','value'), order=('seq',))]
    from harnessad.core.artifact_paths import materialize_resource
    resources={key:materialize_resource(folder,resource) for key,resource in resources.items()}
    from harnessad.core.execution_events import execution_events
    events.extend(execution_events(folder))
    return resources,state,events

def array(r):
    if r['kind']=='image':
        with Image.open(r['path']) as image:return np.array(image.convert('RGB'))
    return np.load(r['path'],allow_pickle=False)

def envelope(mask):
    yy,xx=np.nonzero(mask)
    return [int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)] if len(xx) else None

def iou(a,b):
    if a is None or b is None:return 0.
    x=max(0,min(a[2],b[2])-max(a[0],b[0]));y=max(0,min(a[3],b[3])-max(a[1],b[1]))
    area=lambda v:(v[2]-v[0])*(v[3]-v[1])
    return x*y/max(area(a)+area(b)-x*y,1e-12)

def legal(box,hw):
    try:return len(box)==4 and np.isfinite(box).all() and 0<=box[0]<box[2]<=hw[1] and 0<=box[1]<box[3]<=hw[0]
    except (TypeError,ValueError):return False

def spatial_record(record, task, config):
    resources,state,events=read_episode(record.get('episode'))
    errors=[e for e in events if e['kind']=='tool_result' and e['value'].get('result',{}).get('status')=='error']
    return measure_spatial(record,task,resources,state.get('roots',[]),errors)

def measure_spatial(record,task,resources,roots,errors,*,masks=None,load_array=array):
    if roots and len(roots)!=len(task['views']):raise ValueError('Registered root/view mismatch')
    measurements=[];facts=[];pixel=[];candidates=[]
    for index,view in enumerate(task['views']):
        root=roots[index] if roots else None
        hw=view['shape_hw'];truth=np.zeros(hw,bool)
        if masks is not None:
            if masks[index] is not None:truth=masks[index]
        elif view['mask']:
            pass
            with Image.open(view['mask']) as im:truth=np.array(im.convert('L'))>0
        if root:
            if root not in resources:raise ValueError('Missing root frame')
            with Image.open(view['image']) as im:original=np.array(im.convert('RGB'))
            pass
        findings=[f.get('box') for f in record.get('findings',[]) if f.get('root_image_id')==root]
        invalid=any(not legal(b,hw) for b in findings)
        valid_boxes=[b for b in findings if legal(b,hw)]
        predicted=([min(b[0] for b in valid_boxes),min(b[1] for b in valid_boxes),
            max(b[2] for b in valid_boxes),max(b[3] for b in valid_boxes)] if valid_boxes else None)
        score=iou(envelope(truth),predicted) if record['status']=='complete' and record.get('prediction')=='anomalous' and not invalid else 0.
        if record['label']:measurements.append(score)
        facts.append(dict(view=index,final_box_iou=score if record['label'] else None,illegal_box=invalid,
            final_box_missing=not findings,missed_detection=bool(record['label'] and record.get('prediction')!='anomalous')))
        for r in resources.values():
            if r.get('root_id')!=root:continue
            if r['kind']=='heatmap':
                support=[v for v in resources.values() if v.get('heatmap_id')==r['id']]
                native=np.array_equal(r['to_root'],np.eye(3)) and r['shape']==list(hw)
                if not native or len(support)!=1:
                    facts.append(dict(heatmap_id=r['id'],coverage='unavailable_non_native_or_missing_valid'));continue
                denom=int(truth.sum())
                if masks is not None and not denom:
                    facts.append(dict(heatmap_id=r['id'],gt_valid_fraction=None));continue
                amap=load_array(r);valid=load_array(support[0]).astype(bool)
                facts.append(dict(heatmap_id=r['id'],gt_valid_fraction=float((truth&valid).sum()/denom) if denom else None))
                y=truth[valid];a=amap[valid]
                if y.any() and (~y).any():
                    order=np.argsort(-a,kind='stable');ys=y[order];sorted_a=a[order]
                    ends=np.r_[np.nonzero(np.diff(sorted_a))[0],len(a)-1]
                    tp=np.cumsum(ys)[ends];n=ends+1
                    recall=tp/y.sum();precision=tp/n
                    ap=float(np.sum(np.diff(np.r_[0.,recall])*precision))
                    auc=float((rankdata(a)[y].sum()-y.sum()*(y.sum()+1)/2)/(y.sum()*(~y).sum()))
                    pixel.append(dict(heatmap_id=r['id'],model_id=r['model_id'],auroc=auc,ap=ap,
                        valid_pixels=int(valid.sum()),native_pixels=int(valid.size),positive_pixels=int(y.sum())))
            if r['kind']=='image' and r.get('parent_id') and r.get('display')=='rgb':
                box=root_box([0,0,r['shape'][1],r['shape'][0]],r['to_root'])
                if legal(box,hw):
                    x1,y1,x2,y2=box;covered=int(truth[y1:y2,x1:x2].sum());total=int(truth.sum())
                    facts.append(dict(crop_id=r['id'],box=box,gt_fraction=covered/total if total else None,
                        crop_truncated=bool(covered and covered<total)))
        if record.get('prediction')=='normal':
            candidates.append(dict(role='normal_image_candidate',image_sha256=view['image_sha256'],
                offline_label=record['label'],foreground_verified=False,training_eligible=False))
        for box in valid_boxes:
            candidates.append(dict(role='anomaly_box_candidate',image_sha256=view['image_sha256'],box=box,
                offline_iou=iou(envelope(truth),box),training_eligible=False))
    return dict(box_iou=float(np.mean(measurements)) if measurements else None,
        facts=facts,tool_errors=errors,pixel_metrics=pixel,data_candidates=candidates,
        hypotheses_are_not_causal_conclusions=True,
        metric_definition='Each GT-anomalous task: mean native-view enclosing-box IoU; missed/illegal/missing boxes zero')

def enrich(report,scope,sidecar,config):
    assert_complete(report,scope)
    for record in report['records']:
        task=sidecar['tasks'][record['id']]
        record['spatial']=spatial_record(record,task,config)
        if record['label']:record['box_iou']=record['spatial']['box_iou']
        if 'qa' in task:
            record.setdefault('reference',{})['qa_pairs']=task['qa']
    return report

def scores(report):
    result=classification_scores(report);groups=defaultdict(list)
    for row in report['records']:
        if row['label']:
            from harnessad.workflows.planning import category
            v=row.get('box_iou',0.)
            if not np.isfinite(v) or not 0<=v<=1:raise ValueError('Invalid localization score')
            groups[category(row)].append(v)
    result.update(box_miou=float(np.mean([np.mean(v) for v in groups.values()])),
        loc_at_05=float(np.mean([np.mean(np.array(v)>=.5) for v in groups.values()])),
        localization_by_category={c:float(np.mean(v)) for c,v in groups.items()})
    return result

def decision(old,new):
    nondecline=new['macro_ba']>=old['macro_ba'] and all(new['by_category'][c]>=v for c,v in old['by_category'].items())
    gain=(new['macro_ba']>old['macro_ba'] or (new['macro_ba']==old['macro_ba'] and
        (new['box_miou']>old['box_miou'] or (new['box_miou']==old['box_miou'] and new['tokens']<old['tokens']))))
    return dict(accepted=bool(nondecline and gain and new['coverage']==1),before=old,after=new,
        reason='Require macro/per-category BA nondecline; lexicographic BA, Box mIoU, then fewer tokens')

def paired_gate(before,after,panel):
    if len(before)!=3 or len(after)!=3:raise ValueError('Exactly three independent paired repetitions required')
    for report in before+after:assert_complete(report,panel)
    runs=[r.get('independent_run_identity') for r in before+after]
    if any(not r for r in runs) or len(set(runs))!=6:
        raise ValueError('Paired repetitions must have six distinct execution identities')
    def aggregate(reports):
        values=[scores(r) for r in reports]
        mean={k:float(np.mean([s[k] for s in values])) for k in ('macro_ba','box_miou','loc_at_05','tokens','coverage')}
        mean['by_category']={c:float(np.mean([s['by_category'][c] for s in values])) for c in values[0]['by_category']}
        return mean,dict(repetitions=values,std={k:float(np.std([s[k] for s in values])) for k in ('macro_ba','box_miou','tokens')})
    old,ov=aggregate(before);new,nv=aggregate(after)
    return dict(decision(old,new),variability=dict(reference=ov,candidate=nv),paired_repetitions=3)
