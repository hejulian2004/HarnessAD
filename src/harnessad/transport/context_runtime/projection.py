from copy import deepcopy
import json
import re

from harnessad.core.common import digest, encoded

def _image_id(value):return digest(value)

def _images(messages):
    return {_image_id(part['image_url']):part for message in messages for part in (message.get('content') or [])
        if isinstance(message.get('content'),list) and isinstance(part,dict) and part.get('type')=='image_url'}

def _text_view(value):
    if isinstance(value,dict):
        if value.get('type')=='image_url':return dict(type='archived_image_reference',sha256=_image_id(value['image_url']),visually_read=False)
        return {key:_text_view(item) for key,item in value.items()}
    if isinstance(value,list):return [_text_view(item) for item in value]
    return value

def _summary_history(messages):
    return [_text_view({key: value for key, value in message.items()
        if message.get('role') != 'assistant' or key not in ('reasoning_content', 'responses_output')})
        for message in messages]

def _group_cut(messages,keep):
    starts=[i for i,m in enumerate(messages) if m.get('role')=='assistant']
    cut=starts[-keep] if len(starts)>=keep else (starts[0] if starts else len(messages))
    calls={}
    for i,message in enumerate(messages):
        if message.get('role')=='assistant':
            for call in message.get('tool_calls') or []:calls[call['id']]=i
        elif message.get('role')=='tool':
            start=calls.pop(message.get('tool_call_id'),None)
            if start is not None and start<cut<=i:cut=start
    if calls:cut=min(cut,min(calls.values()))
    return cut

def _project_trajectories(records, budget):
    items = [{key: record[key] for key in ('task_id', 'classification', 'terminal') if key in record}
             for record in records]
    projected = dict(archived_collection=True, total=len(records), sha256=digest(records), items=items)
    remaining = budget - len(encoded(projected).encode())
    for index, (record, item) in enumerate(zip(records, items)):
        if remaining <= 0:
            break
        allowance = remaining // (len(records) - index)
        details = {}
        if isinstance(record.get('final'), dict):
            final = record['final']
            details['final'] = {key: final[key] for key in ('judgment', 'confidence') if key in final}
            if 'selected_heatmaps' in final:
                details['selected_heatmaps'] = final['selected_heatmaps']
        for key in ('label', 'failure', 'dino_admissions', 'trajectory'):
            if record.get(key) is not None:
                details[key] = record[key]
        size = len(encoded(item).encode())
        for key, detail in details.items():
            expanded_size = len(encoded({**item, key: detail}).encode())
            growth = expanded_size - size
            if growth <= allowance:
                item[key] = detail
                size = expanded_size
                allowance -= growth
                remaining -= growth
    return projected

def _projection(value,budget,*,key=''):
    if key=='prefetched_evidence' or re.search(r'constraint|permission|authority|goal|objective|instruction|budget|limit|forbid',key,re.I):return value
    if len(encoded(value).encode())<=budget:return value
    if isinstance(value,dict):
        result={}
        share=max(128,budget//max(1,len(value)))
        for name,item in value.items():
            if name in ('component_assignment','prefetched_evidence','private_validation_provided',
                'selection_authority','active_version','component_names','construction_policy','scope','goal','task_id'):
                result[name]=deepcopy(item)
            else:result[name]=_projection(item,share,key=name)
        return result
    if isinstance(value,list):
        if key=='trajectories' and value and all(isinstance(item,dict) and 'task_id' in item for item in value):
            return _project_trajectories(value, budget)
        return dict(archived_collection=True,total=len(value),sha256=digest(value),
            recent_items=[_projection(v,max(128,budget//4)) for v in value[-2:]])
    if isinstance(value,str):
        n=max(32,budget//4)
        return value[:n]+'\n[Archived middle: '+digest(value)+']\n'+value[-n:]
    return value

def _anchor(message,budget):
    result=deepcopy(message);content=result.get('content')
    def text(value):
        try:
            parsed=json.loads(value)
            return encoded(_projection(parsed,budget)) if isinstance(parsed,(dict,list)) else value
        except (ValueError,TypeError):return value
    if isinstance(content,str):result['content']=text(content)
    elif isinstance(content,list):
        for part in content:
            if part.get('type')=='text':part['text']=text(part.get('text',''))
    return result

def _user_anchors(messages):
    users=[i for i,m in enumerate(messages) if m.get('role')=='user' and
        not (isinstance(m.get('content'),str) and m['content'].startswith('<context_checkpoint'))]
    indexes=([users[0],users[-1]] if users else [])
    for i in users:
        content=messages[i].get('content')
        if isinstance(content,str):
            try:structured=isinstance(json.loads(content),(dict,list))
            except (ValueError,TypeError):structured=False
            if not structured:indexes.append(i)
    return list(dict.fromkeys(indexes))
