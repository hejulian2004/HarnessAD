from copy import deepcopy
import json
from pathlib import Path
from harnessad.core.common import digest, sha, FrozenCodeChanged

def enabled(config):
    return config.get('online_reference_bank',{}).get('category_protocol')=='visual_v2'

def effective_rows(db,snapshot):
    from harnessad.models.reference_governance import events
    ledger=events(db,snapshot['revision'])
    enabled_at=next((e['revision'] for e in ledger if e['kind']=='visual_categories_enabled'),None)
    reviews={};sources={}
    for event in ledger:
        if event['kind']=='visual_sources_registered':sources.update(event['sources'])
    for event in ledger:
        if event['kind']=='visual_membership':reviews[event['contribution_id']]=event
    rows=[]
    for identifier,category,revision,raw in db.select('contributions', ('id','category','revision','value'), where=lambda row: row['revision']<=snapshot['revision'], order=('revision','id')):
        row=dict(json.loads(raw),category=category,original_category=category,revision=revision)
        if identifier in sources:row['visual_source']=sources[identifier]
        if enabled_at is not None:
            review=reviews.get(identifier)
            row['category_verified']=row.get('visual_category_verified') is True or review is not None
            if review:
                pass
                row['category']=review['effective_category'];row['membership_receipt']=review['identity']
        rows.append(row)
    return rows

def enable(store,action_id):
    from harnessad.models.reference_governance import _append,events
    with store.connection() as db:
        db.begin()
        n=db.maximum('commits', 'revision')
        prior=next((e for e in events(db,n) if e['kind']=='visual_categories_enabled'),None)
        if prior:return prior
        return _append(store,db,dict(kind='visual_categories_enabled',authority='visual_rgb_only',protocol='visual_v2'),action_id)

def register(store,name,description,action_id,task_id,*,catalogue_revision=None):
    category=store.category(store.snapshot(),name=name,description=description)
    from harnessad.models.reference_governance import _append
    with store.connection() as db:
        db.begin()
        if catalogue_revision is not None and db.select('categories', ('id',),
                where=lambda row: row['revision']>catalogue_revision, limit=1).fetchone():
            return None
        row=db.select('categories', ('id','name','description'), where=lambda row: row['id']==category['id']).fetchone()
        if row:return dict(id=row[0],name=row[1],description=row[2])
        receipt=_append(store,db,dict(kind='visual_category_created',category=category,task_id=task_id,authority='visual_rgb_only'),action_id)
        db.insert('categories', (category['id'],category['name'],' '.join(name.split()).casefold(),description,receipt['revision']))
    return category

def representatives(store,snapshot,category_id,exclude=(),limit=2,*,allow_inference_test=False):
    store.verify_snapshot(snapshot)
    with store.connection() as db:rows=effective_rows(db,snapshot)
    rows.sort(key=lambda row:(row.get('category_verified') is not False,row['revision'],row['id']))
    blocked = (('acceptance','private_validation','private_audit','final_test','evaluation')
               if allow_inference_test else
               ('test','acceptance','private_validation','private_audit','final_test','evaluation'))
    selected=[];objects=set();exclude=set(exclude)
    for row in rows:
        if row['category']!=category_id or exclude.intersection(row['lineage']):continue
        if row.get('stage') in blocked:continue
        objects_here=tuple(sorted(k for k in row['lineage'] if k.startswith('object:')))
        if not objects_here or objects.intersection(objects_here):continue
        source=row.get('visual_source')
        if not source:continue
        path=Path(source['path'])
        if not path.is_file():raise FileNotFoundError(path)
        selected.append(dict(contribution_id=row['id'],category_id=category_id,feature_sha256=row['sha256'],image=source,objects=list(objects_here)))
        objects.update(objects_here)
        if len(selected)==limit:break
    return selected

def confirm(store,snapshot,contribution_id,category_id,evidence,reason,action_id,task_id):
    if not isinstance(reason,str) or not reason.strip():raise ValueError('Visual compatibility reason required')
    store.verify_snapshot(snapshot)
    with store.connection() as db:
        rows={row['id']:row for row in effective_rows(db,snapshot)}
    row=rows.get(contribution_id)
    if not row:raise ValueError('Contribution outside task snapshot')
    if row.get('stage') in ('test','acceptance','private_validation','private_audit','final_test','evaluation'):raise ValueError('Private references cannot enter visual membership maintenance')
    source=row.get('visual_source')
    if not source or evidence.get('source')!=source or evidence.get('contribution_id')!=contribution_id:
        raise ValueError('Membership requires this contribution RGB evidence')
    store.category(store.snapshot(),category_id=category_id)
    request=dict(kind='visual_membership',contribution_id=contribution_id,original_category=row['original_category'],effective_category=category_id,
        feature_sha256=row['sha256'],image_sha256=source['sha256'],evidence=deepcopy(evidence),reason=reason,task_id=task_id,authority='visual_rgb_only')
    from harnessad.models.reference_governance import _append
    with store.connection() as db:
        db.begin()
        maximum=db.maximum('commits', 'revision')
        current=next((r for r in effective_rows(db,dict(revision=maximum)) if r['id']==contribution_id),None)
        if current is None or (current.get('membership_receipt')!=row.get('membership_receipt') and current['category']!=category_id):
            raise FrozenCodeChanged('Visual membership changed after the review snapshot')
        return _append(store,db,request,action_id)

def register_legacy_sources(store,snapshot,episodes,action_id):
    from harnessad.core.json_store import JsonStore
    from harnessad.core.common import read_json
    store.verify_snapshot(snapshot)
    with store.connection() as db:rows=effective_rows(db,snapshot)
    by_task={}
    for folder in episodes:
        folder=Path(folder).resolve();identity=read_json(folder/'identity.json')
        with JsonStore(folder/'episode.json', readonly=True) as db:
            from harnessad.core.artifact_paths import materialize_resource
            resources={json.loads(raw)['id']:materialize_resource(folder,json.loads(raw)) for raw, in db.select('resources', ('value',)) if json.loads(raw).get('kind')=='image'}
        by_task[identity['sample_id']]=(identity,resources)
    sources={}
    for row in rows:
        provenance=row.get('source_provenance') or {};packet=by_task.get(provenance.get('task_id'))
        if not packet:continue
        identity,resources=packet
        resource=resources.get(provenance.get('root_image_id'))
        if not resource or resource.get('display')!='rgb' or resource.get('parent_id'):raise ValueError('Legacy category evidence must be original registered RGB')
        path=Path(resource['path'])
        if not path.is_file():raise FileNotFoundError(path)
        import numpy as np
        from PIL import Image
        from harnessad.core.data import pixel_hash
        pass
        sources[row['id']]=dict(path=str(path),sha256=sha(path))
    from harnessad.models.reference_governance import _append
    with store.connection() as db:
        db.begin()
        return _append(store,db,dict(kind='visual_sources_registered',sources=sources,authority='host_registered_rgb'),action_id)
