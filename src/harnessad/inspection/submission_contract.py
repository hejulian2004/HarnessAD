from copy import deepcopy
import json
from jsonschema import Draft7Validator
from harnessad.core.common import digest

PROTOCOL = 'inspection_submission_contract_v2'

class SubmissionRejected(ValueError):
    def __init__(self, feedback):
        self.feedback = feedback
        super().__init__('; '.join(item['message'] for item in feedback['violations']))

def violation(rule_id, message, *, root=None, path=None, actions=(), evidence=()):
    return dict(rule_id=rule_id, message=message[:1600], root_image_id=root,
        field_path=list(path or []), known_evidence=list(evidence),
        allowed_next_actions=deepcopy(list(actions)))

def feedback(executor, args, violations):
    state=executor.runtime_state or {}
    observations=state.get('online_observations', [])
    views=[]
    for root in executor.roots:
        maps=[dict(heatmap_id=o['heatmap_id'], overlay_id=o['overlay_id'],
            input_scope=o['input_scope'], family=o['family'],
            **({'model_id':o['model_id']} if o.get('model_id') else {}))
            for o in observations if o['root_image_id']==root]
        views.append(dict(root_image_id=root, known_heatmaps=maps))
    body=dict(protocol=PROTOCOL, status='rejected', operation='submit_inspection',
        scope=dict(category_id=(state.get('online_category') or {}).get('id'),
            root_image_ids=list(executor.roots)), violations=deepcopy(violations), views=views,
        missing_roots=list(dict.fromkeys(v['root_image_id'] for v in violations
            if isinstance(v.get('root_image_id'),str) and v['root_image_id'] in executor.roots)),
        inference_performed=False, active_policy_changed=False)
    body['rejection_id']='inspection:'+digest(dict(arguments_json=json.dumps(args,sort_keys=True,
        allow_nan=True,default=lambda value:type(value).__name__),feedback=body))[:32]
    return body

def reject(executor, args, violations):
    if violations:
        raise SubmissionRejected(feedback(executor,args,violations))

def validate_schema(executor, args, schema):
    violations=[]
    for error in sorted(Draft7Validator(schema).iter_errors(args), key=lambda e:str(list(e.path))):
        path=list(error.path);root=None
        value=args
        try:
            for key in path:value=value[key]
            if path and path[0]=='views':
                row=args['views'][path[1]]
                if isinstance(row,dict) and isinstance(row.get('root_image_id'),str) and row['root_image_id'] in executor.roots:
                    root=row['root_image_id']
            elif path and path[0]=='detector_reviews':
                row=args['detector_reviews'][path[1]]
                if isinstance(row,dict) and isinstance(row.get('heatmap_id'),str):
                    root=next((o['root_image_id'] for o in (executor.runtime_state or {}).get('online_observations',[])
                        if o['heatmap_id']==row.get('heatmap_id')),None)
        except (KeyError,TypeError,IndexError):pass
        missing=([key for key in error.validator_value if key not in value]
            if error.validator=='required' and isinstance(value,dict) else [])
        fields=[path+[key] for key in missing] or [path]
        for field in fields:
            violations.append(violation('submission.schema.'+str(error.validator),
                error.message,root=root,path=field,
                actions=[dict(tool='submit_inspection',instruction='Correct this field using the registered schema and current evidence; retain other valid fields.')]))
    reject(executor,args,violations)

def error_result(exc):
    result=dict(status='error', error=type(exc).__name__, message=str(exc)[:1000])
    if isinstance(exc,SubmissionRejected):result['contract_feedback']=deepcopy(exc.feedback)
    return result
