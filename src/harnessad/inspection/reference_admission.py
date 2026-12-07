from copy import deepcopy
import json
import math
from pathlib import Path

import numpy as np

from harnessad.core.common import FrozenCodeChanged, digest

DEFAULT=dict(mode='immediate',minimum_independent_objects=2,require_calibrated_vfm=True,
             require_accepted_vfm=True,allow_rgb_fallback=False)

def enabled(config):
    value=config.get('online_reference_bank',{}).get('governance',{})
    if value is False:return False
    if not isinstance(value,dict) or set(value)-{'enabled'} or type(value.get('enabled',False)) is not bool:
        raise ValueError('Reference governance requires an explicit boolean enabled setting')
    return value.get('enabled',False)

def validate(value):
    if not isinstance(value,dict) or set(value) not in (set(DEFAULT),set(DEFAULT)-{'mode'}):
        raise ValueError('Invalid reference admission policy')
    if value.get('mode','immediate') not in ('immediate','reviewed'):
        raise ValueError('Reference publication mode must be immediate or reviewed')
    count=value['minimum_independent_objects']
    if type(count) is not int or count<2:
        raise ValueError('Reference admission needs independent physical-object support')
    for key in ('require_calibrated_vfm','require_accepted_vfm','allow_rgb_fallback'):
        if type(value[key]) is not bool:
            raise ValueError('Reference admission switches must be boolean')
    if value['require_accepted_vfm'] is not True or value['allow_rgb_fallback'] is not False:
        raise ValueError('Admission requires accepted fixed-VFM evidence and cannot use RGB fallback')
    return value

def effective_policy(config):
    from harnessad.inspection.decision import policy
    return dict(deepcopy(DEFAULT),**deepcopy(validate(policy(config).get('reference_admission',DEFAULT))))

def _normal(observation,policy,*,local=False):
    decision=observation.get('decision') or {}
    state=decision.get('classification')
    threshold=decision.get('threshold')
    if threshold is None or state=='uncalibrated':
        return not local and not policy['require_calibrated_vfm'] and state=='uncalibrated'
    return type(threshold) in (int,float) and math.isfinite(threshold) and state=='normal'

def _contains(outer,inner):
    return outer[0]<=inner[0] and outer[1]<=inner[1] and outer[2]>=inner[2] and outer[3]>=inner[3]

def _overlap(a,b):
    return min(a[2],b[2])>max(a[0],b[0]) and min(a[3],b[3])>max(a[1],b[1])

def _crop_box(episode,observation,root):
    image=episode.get(observation['image_id'],'image')
    if episode.root_id(image)!=root:return None
    transform=np.asarray(image.get('to_root'),dtype=float)
    if transform.shape!=(3,3) or not np.isfinite(transform).all():return None
    if not np.allclose(transform,[[1,0,transform[0,2]],[0,1,transform[1,2]],[0,0,1]],atol=1e-9):return None
    x,y=transform[:2,2];h,w=image['shape'][:2]
    return [float(x),float(y),float(x+w),float(y+h)]

def candidate_evidence(config,episode,state,final,view,regions,*,source=None,governance=None):
    from harnessad.inspection.decision import policy as decision_policy,visible_images
    rule=effective_policy(config);root=view['root_image_id'];visible=visible_images(episode)
    if rule['mode']!='reviewed':
        raise ValueError('Immediate publication does not run per-task reference review')
    context=dict(policy_identity=digest(decision_policy(config)),rule_identity=digest(rule),
        phase=(governance or {}).get('phase'),governance_policy_identity=(governance or {}).get('policy_identity'),
        root_image_id=root,regions=[list(box) for box in regions],
        prediction=view['judgment'],episode=str(episode.folder),
        authority='predictions_only_no_answers',evidence=[])
    def result(eligible,reason,evidence=()):
        return dict(context,eligible=eligible,reason=reason,evidence=list(evidence))
    if not regions:return result(False,'no_reference_regions')
    if root not in visible:return result(False,'rgb_not_delivered')
    if final.get('rgb_fallback') and not rule['allow_rgb_fallback']:
        return result(False,'rgb_fallback_not_admissible')
    reviews={r.get('heatmap_id'):r for r in final.get('detector_reviews',[])}
    candidates=[]
    for observation in state.get('online_observations',[]):
        if observation.get('root_image_id')!=root or observation.get('family')!='anomalyvfm':continue
        asset=config.get('assets',{}).get(observation.get('model_id'),{})
        if asset.get('family')!='anomalyvfm' or asset.get('provenance',{}).get('excluded_source')!=source:continue
        if observation.get('overlay_id') not in visible:continue
        review=reviews.get(observation.get('heatmap_id'))
        if not review or (rule['require_accepted_vfm'] and review.get('accepted') is not True):continue
        heatmap=episode.get(observation['heatmap_id'],'heatmap')
        overlay=episode.get(observation['overlay_id'],'image')
        if heatmap.get('root_id')!=root or episode.root_id(overlay)!=root:continue
        candidates.append(observation)
    if view['judgment']=='normal':
        full=[o for o in candidates if o.get('input_scope')=='full_image']
        contrary=[o for o in candidates if (o.get('decision') or {}).get('classification')=='anomalous']
        if contrary:return result(False,'contrary_vfm_evidence')
        normal=[o for o in full if _normal(o,rule)]
        if not normal:return result(False,'no_independent_normal_full_vfm')
        return result(True,'normal_rgb_and_independent_vfm',
            ['rgb:'+root]+['vfm:'+o['heatmap_id'] for o in normal])
    if view['judgment']!='anomalous':return result(False,'invalid_view_prediction')
    normal=[]
    for observation in candidates:
        if observation.get('input_scope')!='crop' or not _normal(observation,rule,local=True):continue
        box=_crop_box(episode,observation,root)
        if box is None or any(_overlap(box,excluded) for excluded in view.get('boxes',[])):continue
        normal.append((box,observation))
    used=[]
    for region in regions:
        support=next((o for box,o in normal if _contains(box,region)),None)
        if support is None:return result(False,'normal_local_vfm_missing_for_reference_region')
        used.append('vfm:'+support['heatmap_id'])
    return result(True,'anomaly_complement_locally_verified', ['rgb:'+root]+list(dict.fromkeys(used)))

def _latest_reviews(store,snapshot,category_id):
    result={}
    with store.connection() as db:
        rows=db.select('commits', ('value',), where=lambda row: row['revision']<=snapshot['revision'], order=('revision',))
        for raw, in rows:
            receipt=json.loads(raw)
            for review in receipt.get('admission_reviews',[]):
                if review.get('category_id')==category_id:
                    result[review['contribution_id']]=review.get('admission',{})
    return result

def _physical_groups(values,selected=None):
    parents=list(range(len(values)));seen={}
    def find(i):
        while parents[i]!=i:parents[i]=parents[parents[i]];i=parents[i]
        return i
    for index,value in enumerate(values):
        for key in value.get('lineage',[]):
            if key in seen:
                a,b=find(index),find(seen[key]);parents[max(a,b)]=min(a,b)
            else:seen[key]=index
    return len({find(index) for index,value in enumerate(values)
                if selected is None or value['id'] in selected})

def _operation(store,kind,action_id,snapshot,governance,extra,make_plan):
    binding=digest(dict(kind=kind,action_id=action_id,snapshot=snapshot,extra=extra,
        phase=governance['phase'],policy_identity=governance['policy_identity']))
    key='automatic-reference:'+kind+':'+digest(action_id)
    completed=store.maintenance_result(key,binding)
    if completed is not None:return completed['result']
    intent=store.maintenance_result(key+':intent',binding)
    if intent is None:
        plan=make_plan()
        intent=store.record_maintenance(key+':intent',binding,plan,
            phase=governance['phase'],policy_identity=governance['policy_identity'])
    plan=intent['result'];result=deepcopy(plan['result'])
    transition=plan.get('transition')
    if transition:
        receipt=store.transition(transition['ids'],transition['status'],transition['reason'],transition['evidence'],
            phase=governance['phase'],policy_identity=governance['policy_identity'],
            action_id=key+':transition',authority='predictions_only')
        result['transition']=receipt
    return store.record_maintenance(key,binding,result,
        phase=governance['phase'],policy_identity=governance['policy_identity'])['result']

def maintain(store,config,category_id,action_id,*,as_of=None):
    if not enabled(config):return dict(status='legacy',activated=[])
    if effective_policy(config)['mode']!='reviewed':return dict(status='immediate',activated=[])
    from harnessad.inspection.decision import policy as decision_policy
    snapshot=store.snapshot(as_of);governance=store.governance(snapshot)
    if governance is None:raise FrozenCodeChanged('Governed admission requires a phase-bound store')
    rule=effective_policy(config);identity=digest(decision_policy(config))
    def plan():
        reviews=_latest_reviews(store,snapshot,category_id)
        all_values=store.list_contributions(snapshot)
        values=[value for value in all_values if value['category']==category_id]
        current=store.states(store.snapshot());eligible=[]
        for value in values:
            review=reviews.get(value['id'],value.get('admission',{}))
            latest=current.get(value['id'],{})
            if (value['status'] not in ('candidate','active') or latest.get('status') not in ('candidate','active') or
                    review.get('eligible') is not True or review.get('authority')!='predictions_only_no_answers' or
                    review.get('policy_identity')!=identity or
                    review.get('governance_policy_identity')!=governance['policy_identity']):continue
            if latest['status']=='candidate' and latest.get('revision',0)>snapshot['revision']:continue
            eligible.append(value)
        independent=_physical_groups(all_values,{value['id'] for value in eligible})
        if independent<rule['minimum_independent_objects']:
            return dict(result=dict(status='pending_independent_support',activated=[],independent_objects=independent,
                required=rule['minimum_independent_objects']))
        ids=sorted(value['id'] for value in eligible if value['status']=='candidate' and
                   current[value['id']]['status']=='candidate')
        if not ids:return dict(result=dict(status='unchanged',activated=[],independent_objects=independent))
        evidence=['admission:'+digest(reviews.get(value['id'],value.get('admission',{}))) for value in eligible]
        return dict(result=dict(status='activated',activated=ids,independent_objects=independent),
            transition=dict(ids=ids,status='active',reason='Independent physical-object RGB and fixed-VFM evidence',
                evidence=evidence))
    return _operation(store,'admission',action_id,snapshot,governance,
        dict(category_id=category_id,decision_policy=identity),plan)

def quarantine_conflicts(store,config,sample,episode,state,final,receipt,action_id):
    if not enabled(config):return dict(status='legacy',quarantined=[])
    if effective_policy(config)['mode']!='reviewed':return dict(status='immediate',quarantined=[])
    from harnessad.inspection.decision import visible_images
    snapshot=store.snapshot(receipt['revision']);governance=store.governance(snapshot)
    if governance is None:raise FrozenCodeChanged('Automatic quarantine requires a phase-bound store')
    roots=state.get('roots',[])
    sources={root:source for root,source in zip(roots,[sample]+sample.get('views',[]))}
    visible=visible_images(episode)
    reviews={r.get('heatmap_id'):r for r in final.get('detector_reviews',[])}
    def plan():
        facts=[]
        if not final.get('rgb_fallback'):
            for view in final.get('views',[]):
                root=view['root_image_id'];source=sources.get(root)
                if view.get('judgment')!='anomalous' or root not in visible or not source:continue
                original=episode.get(root,'image');h,w=original['shape'][:2]
                for observation in state.get('online_observations',[]):
                    decision=observation.get('decision') or {};threshold=decision.get('threshold')
                    if (observation.get('root_image_id')!=root or observation.get('family')!='anomalyvfm' or
                            type(threshold) not in (int,float) or not math.isfinite(threshold) or
                            decision.get('classification')!='anomalous' or
                            observation.get('overlay_id') not in visible):continue
                    asset=config.get('assets',{}).get(observation.get('model_id'),{})
                    review=reviews.get(observation.get('heatmap_id'))
                    if (asset.get('family')!='anomalyvfm' or
                            asset.get('provenance',{}).get('excluded_source')!=source.get('source',sample.get('source')) or
                            not review or review.get('accepted') is not True):continue
                    heatmap=episode.get(observation['heatmap_id'],'heatmap')
                    overlay=episode.get(observation['overlay_id'],'image')
                    if heatmap.get('root_id')!=root or episode.root_id(overlay)!=root:continue
                    frame=([0,0,w,h] if observation.get('input_scope')=='full_image' else
                        _crop_box(episode,observation,root) if observation.get('input_scope')=='crop' else None)
                    if frame is None:continue
                    for box in view.get('boxes',[]):
                        if _overlap(frame,box):facts.append(dict(pixel_sha256=source['pixel_sha256'],box=box,
                            evidence=['rgb:'+root,'vfm:'+observation['heatmap_id'],'predicted-anomaly-box:'+digest(box)]))
        current=store.states(store.snapshot());ids=[];evidence=[]
        for value in store.list_contributions(snapshot):
            latest=current.get(value['id'],{})
            if (value['status'] not in ('active','candidate') or latest.get('status') not in ('active','candidate') or
                    latest.get('revision',0)>snapshot['revision']):continue
            matches=[fact for fact in facts if value.get('pixel_sha256')==fact['pixel_sha256'] and
                any(_overlap(region,fact['box']) for region in value.get('regions',[]))]
            if not matches:continue
            ids.append(value['id']);evidence.extend(item for fact in matches for item in fact['evidence'])
        ids=sorted(set(ids));evidence=list(dict.fromkeys(evidence))
        result=dict(status='quarantined' if ids else 'no_confirmed_same_pixel_conflict',quarantined=ids,
            source_revision=snapshot['revision'])
        return dict(result=result,**(dict(transition=dict(ids=ids,status='quarantined',
            reason='Current same-pixel RGB anomaly and calibrated accepted fixed-VFM evidence',evidence=evidence)) if ids else {}))
    return _operation(store,'quarantine',action_id,snapshot,governance,
        dict(final=digest(final),sample_id=sample['id']),plan)
