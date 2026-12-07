from copy import deepcopy
import json
from harnessad.core.common import FrozenCodeChanged
from harnessad.inspection.routing import detector_catalog

def model_ids(config,sample):
    rows=detector_catalog(config,sample,include_unselected=True)
    vfms=[row['model_id'] for row in rows if row['family']=='anomalyvfm' and
        config['assets'][row['model_id']].get('provenance',{}).get('excluded_source')==sample['source']]
    dinos=[row['model_id'] for row in rows if row['family']=='anomalydino']
    if len(vfms)!=1 or len(dinos)!=1:raise ValueError('Exactly one source-excluded VFM and one registered online DINO are required per view')
    return dict(vfm_model_id=vfms[0],dino_model_id=dinos[0])

def bind_contracts(contracts,config,sample):
    result=deepcopy(contracts)
    choices=[row['model_id'] for row in detector_catalog(config,sample,include_unselected=True)]
    for item in result:
        function=item['function']
        if function['name'] in ('detect','detect_crop'):
            function['parameters']['properties']['model_id']=dict(type='string',enum=choices)
            scope=(' Omit image_id to process all original views; provide image_id to process one image.' if function['name']=='detect' else ' Fresh crop inference always requires image_id and bbox; there is no all-image crop default.')
            function['description']+=scope+' Use an exact registered model_id, never a detector family name. Category selection returns required_detection_calls; batch independent calls in one assistant turn and reserve a later turn to review and submit.'
    return result

def remaining(executor):
    state=executor.runtime_state
    if not state.get('online_category'):return []
    observations=state.get('online_observations',[]);result=[]
    for root in dict.fromkeys(executor.roots):
        receipt=state.get('dino_availability',{}).get(root)
        if not receipt:raise FrozenCodeChanged('Missing per-view detector availability receipt')
        ids=model_ids(executor.config,executor.root_samples[root])
        if any(receipt.get(k)!=v for k,v in ids.items()):raise FrozenCodeChanged('Persisted detector model IDs changed')
        models=[ids['vfm_model_id']]+([ids['dino_model_id']] if receipt['available'] else [])
        for model in models:
            if any(o['root_image_id']==root and o['input_scope']=='full_image' and o['model_id']==model for o in observations):continue
            result.append(dict(image_id=root,model_id=model,reason='Required per-view source-excluded or independent-reference evidence'))
    return result

def grouped(executor,calls=None):
    calls=remaining(executor) if calls is None else calls
    groups={}
    for call in calls:groups.setdefault(call['model_id'],[]).append(call)
    result=[]
    for model,items in groups.items():
        if {item['image_id'] for item in items}==set(executor.roots):
            result.append(dict(model_id=model,reason=items[0]['reason']))
        else:result.extend(items)
    return result

def notice(executor,budget):
    if not executor.runtime_state.get('online_category'):return ' Describe current RGB and select its visual category; selection will return exact required detector calls.'
    calls=remaining(executor);feedback=budget.feedback()
    minimum=2 if calls else 1
    value=dict(missing_required_calls=calls,recommended_detection_calls=grouped(executor,calls),minimum_model_rounds_including_review_and_submission=minimum,
        remaining_model_rounds=feedback['remaining']['model_calls'],remaining_tool_operations=feedback['remaining']['tool_calls'])
    text=' Mandatory evidence plan: '+json.dumps(value)+'. '
    if calls:
        text+='Use recommended_detection_calls: omit image_id for all original views, or provide one image_id for one view. Batch the independent missing detect calls in one assistant response; then inspect the returned overlays and submit on a later response. Do not repeat obtained full-view evidence or submit before all required evidence is obtained. '
        if len(calls)>feedback['remaining']['tool_calls'] or feedback['remaining']['model_calls']<=minimum:
            text+='Budget is tight: prioritize the missing mandatory evidence and reserve a later model round for review and submission. Never waive mandatory evidence to fit the fixed cap; an incomplete task must remain explicit. '
    else:text+='Mandatory full-view detector evidence is present. Review and submit; use a real crop only for an unresolved visual question or required conflict check. '
    return text
