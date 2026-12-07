from copy import deepcopy
import json
from harnessad.core.common import digest, sha, read_json, FrozenCodeChanged
from harnessad.models import visual_categories as visual
from harnessad.models.online_memory import lineage

TOOLS={'describe_memory_object','read_memory_representatives'}

def intent(session,kind,arguments):
    value=dict(kind=kind,task_id=session.sample['id'],arguments=deepcopy(arguments),episode_identity=digest(read_json(session.episode.folder/'identity.json')))
    action='visual:'+digest(value)
    session.state.setdefault('visual_intents',{})[action]=value
    session.episode.checkpoint(session.state)
    return action

def execute(session,executor,name,args):
    state=session.state
    catalogue_snapshot=state.get('visual_catalogue_snapshot',session.snapshot)
    if name=='describe_memory_object':
        if state.get('online_category_locked'):raise ValueError('Category locked after detector evidence')
        if not args['description'].strip():raise ValueError('Describe visible shape and structure')
        state['visual_description']=args['description'];session.episode.checkpoint(state)
        return dict(description_recorded=True,next='Query visual category candidates; defects do not define object categories')
    if not state.get('visual_description'):raise ValueError('Describe shape, structure and appearance from current RGB before querying categories')
    if name=='list_memory_categories':
        if args.get('offset',0)==0:
            catalogue_snapshot=session.store.snapshot()
            state['visual_catalogue_snapshot']=catalogue_snapshot
            session.episode.checkpoint(state)
        result=session.store.categories(catalogue_snapshot,args.get('offset',0),query=args.get('query'))
        for category in result['categories']:
            rows=session.store.list_contributions(catalogue_snapshot,category['id'])
            category['reference_contributions']=len(session.store.references(session.reference_snapshot,category['id'],lineage(session.sample)))
            category['stored_contributions']=len(rows)
            category['evidence_refs']=[r['id'] for r in rows[:2]]
            category['read_representatives_tool_call']=dict(name='read_memory_representatives',arguments=dict(category_id=category['id']))
        return result
    if name=='read_memory_representatives':
        session.store.category(catalogue_snapshot,category_id=args['category_id'])
        allow_test = 'paper_memory' in session.config and session.config['paper_memory'].get('role') == 'inference'
        rows=visual.representatives(session.store,catalogue_snapshot,args['category_id'],lineage(session.sample),allow_inference_test=allow_test)
        images=[]
        for row in rows:
            image=session.episode.ingest(row['image']['path'])
            evidence=dict(contribution_id=row['contribution_id'],category_id=args['category_id'],source=row['image'],image_id=image['id'])
            state.setdefault('visual_evidence',{})[row['contribution_id']]=evidence;images.append(image['id'])
        session.episode.checkpoint(state)
        return dict(images=images,representatives=[state['visual_evidence'][row['contribution_id']] for row in rows],actual_count=len(rows),maximum=2)
    if name!='select_memory_category':raise ValueError('Unknown visual category tool')
    if state.get('online_category_locked'):raise ValueError('Category is locked after the first detector attempt')
    reason=args.get('reason','').strip()
    if not reason:raise ValueError('Explain visual category compatibility or incompatibility')
    if bool(args.get('category_id'))==bool(args.get('name')):raise ValueError('Select exactly one existing ID or new name')
    if args.get('category_id'):
        if args['category_id']==(state.get('online_category') or {}).get('id'):category=deepcopy(state['online_category'])
        else:category=session.store.category(catalogue_snapshot,category_id=args['category_id'])
    elif args.get('name'):
        category=session.store.category(session.snapshot,name=args['name'],description=args.get('description',''))
        with session.store.connection() as db:
            existing=db.select('categories', ('id','name','description','revision'), where=lambda row: row['id']==category['id']).fetchone()
        if existing:
            category=dict(id=existing[0],name=existing[1],description=existing[2])
    else:raise ValueError('Select an existing ID or create a visual name')
    with session.store.connection() as db:
        exists=db.select('categories', ('id',), where=lambda row: row['id']==category['id']).fetchone()
    examples = []
    creation_action = next((key for key, value in state.get('visual_intents', {}).items()
        if value['kind']=='visual_category_created' and value['arguments']==args), None)
    if exists:
        from harnessad.inspection.decision import visible_images
        visible = visible_images(session.episode)
        examples=[e for e in state.get('visual_evidence',{}).values() if e['category_id']==category['id'] and e['image_id'] in visible]
        count=len(session.store.list_contributions(catalogue_snapshot,category['id']))
        if count and not examples:raise ValueError('Reuse requires actually inspected representative RGB evidence')
    else:
        creation_action=intent(session,'visual_category_created',args)
        category=visual.register(session.store,category['name'],category['description'],creation_action,session.sample['id'],
            catalogue_revision=catalogue_snapshot['revision'])
        if category is None:
            state['visual_intents'].pop(creation_action,None)
            session.episode.checkpoint(state)
            return dict(status='category_directory_updated',category_bound=False,
                next_tool_call=dict(name='list_memory_categories',arguments=dict(offset=0)),
                instruction='Another concurrent task created a category after your directory snapshot. Refresh the directory, inspect relevant representatives, and reuse it when visually compatible. Create a distinct category only if none matches. No category or reference features were written by this call.')
    created = None
    if creation_action is not None:
        with session.store.connection() as db:
            record = db.select('governance_events', ('value',), where=lambda row: row['action_id']==creation_action).fetchone()
        if record:
            created = json.loads(record[0])
            if (created.get('category') != category or created.get('task_id') != session.sample['id'] or created.get('kind') != 'visual_category_created'):
                raise FrozenCodeChanged('Visual category creation receipt changed')
    state['online_category']=category
    from harnessad.inspection.evidence_plan import model_ids,remaining,grouped
    availability={root:dict(model_ids(session.config,executor.root_samples[root]),available=bool(session.store.references(session.reference_snapshot,category['id'],lineage(executor.root_samples[root]))),snapshot=session.reference_snapshot,category_id=category['id']) for root in executor.roots}
    availability={root:dict(value,identity=digest(value)) for root,value in availability.items()}
    state['dino_availability']=availability
    state['category_selection']=dict(reason=reason,description=state['visual_description'],
        mode='create' if created else 'reuse',creation_receipt=created,representatives=deepcopy(examples))
    session.config['_online_task']=session.context();session.episode.checkpoint(state)
    return dict(category=category,dino_availability=availability,required_detection_calls=remaining(executor),recommended_detection_calls=grouped(executor),
        execution_guidance='Batch independent required_detection_calls in one model turn. Reserve a later turn to review all returned overlays before submission within the fixed task budget.',note='Category bound only. Call source-excluded VFM for every view and DINO only where available; no detectors were executed')

def availability_receipt(session,root):
    if not session.state.get('online_category'):raise ValueError('Visually select a category before detector calls')
    receipt=session.state.get('dino_availability',{}).get(root)
    if not receipt or receipt['snapshot'] != session.reference_snapshot or receipt['category_id'] != session.state['online_category']['id']:raise FrozenCodeChanged('Persisted category availability receipt changed')
    return receipt

def before_detect(session,root,family):
    receipt=availability_receipt(session,root)
    if family=='anomalydino' and not receipt['available']:raise ValueError('AnomalyDINO unavailable: no independent verified category references')
    session.state['online_category_locked']=True
    session.episode.checkpoint(session.state)
