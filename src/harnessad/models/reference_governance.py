from copy import deepcopy
import json
import re

from harnessad.core.common import FrozenCodeChanged, digest, encoded

STATES = {'candidate', 'active', 'quarantined', 'disabled'}
_DEVELOPMENT = {'train', 'development', 'discovery', 'discovery_learning'}
_TEST = {'test', 'acceptance', 'private_validation', 'private_audit', 'final_test', 'evaluation'}

def normalize_phase(value):
    if not isinstance(value, str):
        raise ValueError('Reference phase must be a declared stage')
    value=value.strip().casefold()
    if value in _DEVELOPMENT:return 'development'
    if value in _TEST:return 'test'
    raise ValueError('Unknown reference phase')

def _policy(value):
    if not isinstance(value,str) or not re.fullmatch('[0-9a-f]{64}',value):
        raise ValueError('Reference policy identity must be a SHA256 fingerprint')
    return value

def _text(value,name):
    if not isinstance(value,str) or not value.strip() or len(value)>8000:
        raise ValueError('Reference '+name+' must be nonempty text')
    return value

def events(db,revision):
    rows=[]
    for number,action_id,raw in db.select('governance_events', ('revision','action_id','value'),
            where=lambda row: row['revision']<=revision, order=('revision',)):
        value=json.loads(raw)
        if value.get('revision')!=number or value.get('action_id')!=action_id:
            raise FrozenCodeChanged('Reference governance event changed')
        rows.append(value)
    return rows

def current(db,revision):
    return next((e for e in reversed(events(db,revision)) if e['kind']=='phase'),None)

def _append(store,db,request,action_id,*,revision=None):
    binding=digest(request)
    prior=db.select('governance_events', ('value',), where=lambda row: row['action_id']==action_id).fetchone()
    if prior:
        value=json.loads(prior[0])
        pass
        return value
    if revision is None:
        cursor=db.insert('commits', ('__reference_governance__:'+action_id,binding,'{}'), ('task','binding','value'))
        revision=cursor.lastrowid
    value=dict(request,revision=revision,action_id=action_id,request_identity=binding)
    value['identity']=digest(value)
    db.insert('governance_events', (revision,action_id,encoded(value)))
    if request['kind'] not in ('candidate','contribution'):
        db.update('commits', {'binding':binding,'value':encoded(dict(
            status='governance_event',revision=revision,event_identity=value['identity']))}, where=lambda row: row['revision']==revision)
    return value

def ensure_phase(store,phase,policy_identity,*,action_id=None):
    phase=normalize_phase(phase);policy_identity=_policy(policy_identity)
    if action_id is not None:_text(action_id,'action ID')
    with store.connection() as db:
        db.begin()
        maximum=db.maximum('commits', 'revision')
        prior=current(db,maximum)
        if prior and prior['phase']=='test':
            if phase!='test':raise ValueError('Returning to development requires a new reference branch')
            pass
        if prior and prior['phase']==phase and prior['policy_identity']==policy_identity:
            number=maximum
        else:
            request=dict(kind='phase',phase=phase,policy_identity=policy_identity,
                authority='predictions_only',previous_phase_identity=(prior or {}).get('identity'),
                baseline_snapshot=store._snapshot_db(db,maximum) if phase=='test' else None)
            value=_append(store,db,request,action_id or 'phase:'+digest(request));number=value['revision']
    return governance(store,store.snapshot(number))

def governance(store,snapshot):
    store.verify_snapshot(snapshot)
    with store.connection() as db:value=current(db,snapshot['revision'])
    if value is None:return None
    value=deepcopy(value)
    value['event_identity']=value.pop('identity')
    baseline=value.get('baseline_snapshot')
    if baseline:
        rebound=store.snapshot(baseline['revision'])
        if any(rebound[k]!=baseline[k] for k in ('backbone','revision','commits','content')):
            raise FrozenCodeChanged('Reference test baseline changed')
        value['baseline_origin_snapshot']=baseline
        value['baseline_snapshot']=rebound
    value['identity']=digest(value)
    return value

def _states(db,snapshot,category_id=None):
    rows=list(db.select('contributions', ('id','category','revision','value'), where=lambda row: row['revision']<=snapshot['revision'], order=('revision','id')))
    ledger=events(db,snapshot['revision'])
    phase=next((e for e in reversed(ledger) if e['kind']=='phase'),None)
    initial=next((e for e in ledger if e['kind']=='phase'),None)
    result={identifier:dict(status='candidate' if phase else 'active',revision=(initial or {}).get('revision',number),
        reason='legacy_contribution_pending_review' if phase else 'legacy_unguarded_reference',evidence=[],
        phase=(phase or {}).get('phase'),policy_identity=(phase or {}).get('policy_identity'),action_id=None,
        ground_truth_blocked=False)
        for identifier,_,number,_ in rows}
    for event in ledger:
        changes=([(identifier,'quarantined') for identifier in event['withdrawn_ids']]+
                 [(identifier,'active') for identifier in event['added_ids']]
                 if event['kind']=='development_correction' else
                 [(identifier,event['status']) for identifier in event['ids']]
                 if event['kind'] in ('candidate','transition','contribution') else [])
        for identifier,status in changes:
            if identifier in result:
                blocked=result[identifier].get('ground_truth_blocked',False) or (
                    event['kind']=='development_correction' and status=='quarantined')
                result[identifier]={key:deepcopy(event.get(key)) for key in (
                    'revision','reason','evidence','phase','policy_identity','action_id','authority')}
                result[identifier]['status']=status
                result[identifier]['ground_truth_blocked']=blocked
    if category_id is not None:
        from harnessad.models.visual_categories import effective_rows
        selected={row['id'] for row in effective_rows(db,snapshot) if row['category']==category_id}
        result={key:value for key,value in result.items() if key in selected}
    return result

def states(store,snapshot,category_id=None):
    store.verify_snapshot(snapshot)
    with store.connection() as db:return _states(db,snapshot,category_id)

def list_contributions(store,snapshot,category_id=None):
    store.verify_snapshot(snapshot)
    with store.connection() as db:
        state=_states(db,snapshot,category_id)
        from harnessad.models.visual_categories import effective_rows
        rows=effective_rows(db,snapshot)
    return [dict(row,status=state[row['id']]['status'],state=state[row['id']]) for row in rows
        if category_id is None or row['category']==category_id]

def state_summary(store,snapshot):
    records=list_contributions(store,snapshot)
    context=governance(store,snapshot)
    counts={status:sum(row['status']==status for row in records) for status in sorted(STATES)}
    active=[row for row in records if row['status']=='active' and row.get('category_verified') is not False]
    baseline=(context or {}).get('baseline_snapshot')
    if baseline:
        stable={identifier for identifier,value in states(store,baseline).items() if value['status']=='active'}
    else:stable={row['id'] for row in records} if context is None else set()
    pools={}
    for name in ('stable','online'):
        selected=[row for row in active if (row['id'] in stable)==(name=='stable')]
        pools[name]=dict(contributions=len(selected),features=sum(row['count'] for row in selected))
    value=dict(snapshot=deepcopy(snapshot),governed=context is not None,
        status='governed' if context else 'legacy',phase=(context or {}).get('phase'),
        policy_identity=(context or {}).get('policy_identity'),baseline_snapshot=deepcopy(baseline),
        counts=counts,total_contributions=len(records),total_features=sum(row['count'] for row in records),
        active_features=sum(row['count'] for row in active),pools=pools,
        unverified_category_contributions=sum(row.get('category_verified') is False for row in records),
        ground_truth_blocked_contributions=sum(row['state'].get('ground_truth_blocked',False) for row in records),
        query_scope='Active membership before task-specific image/object lineage exclusion')
    return dict(value,identity=digest(value))

def _maintenance(db,action_id,binding=None):
    row=db.select('governance_events', ('revision','value'), where=lambda row: row['action_id']==action_id).fetchone()
    if row is None:return None
    value=json.loads(row[1])
    if (value.get('kind') != 'maintenance' or value.get('action_id') != action_id or value.get('revision') != row[0]):
        raise FrozenCodeChanged('Reference maintenance marker changed')
    pass
    commit=db.select('commits', ('binding','value'), where=lambda item: item['revision']==row[0]).fetchone()
    if (commit is None):
        raise FrozenCodeChanged('Reference maintenance commit changed')
    return value

def maintenance_result(store,action_id,binding=None):
    _text(action_id,'maintenance action ID')
    if binding is not None:_text(binding,'maintenance binding')
    with store.connection() as db:return _maintenance(db,action_id,binding)

def record_maintenance(store,action_id,binding,result,*,phase,policy_identity):
    _text(action_id,'maintenance action ID');_text(binding,'maintenance binding')
    phase=normalize_phase(phase);policy_identity=_policy(policy_identity)
    if not isinstance(result,dict):raise ValueError('Reference maintenance result must be an object')
    request=dict(kind='maintenance',binding=binding,result=deepcopy(result),phase=phase,
        policy_identity=policy_identity,authority='predictions_only')
    with store.connection() as db:
        db.begin()
        prior=_maintenance(db,action_id,binding)
        if prior is not None:
            pass
            return prior
        maximum=db.maximum('commits', 'revision')
        context=current(db,maximum)
        if not context or context['phase'] != phase:
            raise ValueError('Reference maintenance does not match the current phase and frozen policy')
        return _append(store,db,request,action_id)

def _correction(store,db,action_id,binding=None):
    row=db.select('governance_events', ('revision','value'), where=lambda row: row['action_id']==action_id).fetchone()
    if row is None:return None
    value=json.loads(row[1])
    if (value.get('kind') != 'development_correction' or value.get('action_id') != action_id or value.get('revision') != row[0]):
        raise FrozenCodeChanged('Development reference correction event changed')
    pass
    commit=db.select('commits', ('binding','value'), where=lambda item: item['revision']==row[0]).fetchone()
    if (not commit):
        raise FrozenCodeChanged('Development reference correction commit changed')
    receipt=deepcopy(value);receipt['event_identity']=receipt.pop('identity')
    original=value['before_snapshot'];before=store._snapshot_db(db,original['revision'])
    if any(before[key]!=original[key] for key in ('backbone','revision','commits','content')):
        raise FrozenCodeChanged('Development reference correction origin changed')
    receipt['before_snapshot']=before
    receipt['after_snapshot']=store._snapshot_db(db,value['revision'])
    receipt['identity']=digest(receipt)
    return receipt

def development_correction_result(store,action_id,binding=None):
    _text(action_id,'correction action ID')
    if binding is not None:digest(binding)
    with store.connection() as db:return _correction(store,db,action_id,binding)

def development_correction(store,action_id,binding,withdraw_ids,additions,reason,evidence,*,policy_identity,phase='development',expected_snapshot=None):
    from harnessad.core.common import sha
    phase=normalize_phase(phase);policy_identity=_policy(policy_identity)
    if phase!='development':raise ValueError('Ground-truth correction is forbidden in test phase')
    _text(action_id,'correction action ID');_text(reason,'correction reason')
    if binding is None:raise ValueError('Development correction requires an explicit binding')
    digest(binding)
    if (not isinstance(withdraw_ids,list) or len(set(withdraw_ids))!=len(withdraw_ids) or
            any(not isinstance(key,str) or not key for key in withdraw_ids)):
        raise ValueError('Development withdrawals require unique contribution IDs')
    if not isinstance(additions,list):raise ValueError('Development supplements must be a list')
    if not isinstance(evidence,list) or not evidence:raise ValueError('Development correction requires source evidence')
    digest(evidence)
    for packet in additions:
        if not isinstance(packet,dict) or set(packet)!={'category','contributions'}:
            raise ValueError('Development supplement requires category and contributions')
        category=packet['category']
        if (not isinstance(category,dict) or not {'id','name'}<=set(category) or
                not isinstance(category['id'],str) or not category['id'] or
                not isinstance(category['name'],str) or not category['name'].strip() or
                not isinstance(category.get('description',''),str) or not isinstance(packet['contributions'],list)):
            raise ValueError('Invalid development supplement category')
        for item in packet['contributions']:
            if not isinstance(item,dict) or not isinstance(item.get('id'),str) or not item['id']:
                raise ValueError('Invalid development supplement contribution')
            if item['id'] in withdraw_ids:raise ValueError('A correction cannot withdraw and add the same contribution')
    operation=dict(kind='development_correction',binding=deepcopy(binding),withdraw_ids=list(withdraw_ids),
        additions=deepcopy(additions),reason=reason,evidence=deepcopy(evidence),phase=phase,
        policy_identity=policy_identity,authority='development_ground_truth_after_reflection')
    if expected_snapshot is not None:
        if not isinstance(expected_snapshot,dict):raise ValueError('Expected correction snapshot must be an object')
        operation['expected_snapshot']=deepcopy(expected_snapshot)
    operation_identity=digest(operation)
    with store.connection() as db:
        db.begin()
        maximum=db.maximum('commits', 'revision')
        context=current(db,maximum)
        if not context or context['phase'] != 'development':
            raise ValueError('Development correction does not match the current development phase and policy')
        prior=_correction(store,db,action_id,binding)
        if prior is not None:
            pass
            return prior
        before=store._snapshot_db(db,maximum)
        if expected_snapshot is not None and before!=expected_snapshot:
            raise FrozenCodeChanged('Development correction reference snapshot changed since planning')
        old_states=_states(db,dict(revision=maximum))
        if any(identifier not in old_states for identifier in withdraw_ids):
            raise ValueError('Development withdrawal is outside this store')
        withdrawn=[identifier for identifier in withdraw_ids if old_states[identifier]['status']!='disabled']
        terminal=[identifier for identifier in withdraw_ids if old_states[identifier]['status']=='disabled']
        cursor=db.insert('commits', ('__reference_governance__:'+action_id,operation_identity,'{}'), ('task','binding','value'))
        revision=cursor.lastrowid;added=[];dedup=[];features=0
        for packet in additions:
            category=packet['category'];canonical=' '.join(category['name'].split()).casefold()
            existing=db.select('categories', ('id','canonical'),
                where=lambda row: row['id']==category['id'] or row['canonical']==canonical).fetchall()
            if any(identifier!=category['id'] or name!=canonical for identifier,name in existing):
                raise FrozenCodeChanged('Development correction category identity changed')
            for item in packet['contributions']:
                identifier=item['id']
                if db.select('contributions', ('id',), where=lambda row: row['id']==identifier).fetchone():
                    dedup.append(identifier);continue
                if (not isinstance(item.get('path'),str) or not isinstance(item.get('sha256'),str) or
                        type(item.get('count')) is not int or item['count']<1 or
                        not isinstance(item.get('lineage'),list) or any(not isinstance(key,str) for key in item['lineage'])):
                    raise ValueError('Invalid corrected normal feature record')
                db.insert('categories', (category['id'],category['name'],canonical,category.get('description',''),revision), ignore=True)
                db.insert('contributions', (identifier,category['id'],revision,encoded(item)))
                added.append(identifier);features+=item['count']
        request=dict(operation,operation_identity=operation_identity,before_snapshot=before,
            withdrawn_ids=sorted(withdrawn),withdrawn_count=len(withdrawn),
            withdraw_skipped_disabled_ids=sorted(terminal),added_ids=sorted(added),added_count=len(added),
            added_features=features,dedup_ids=sorted(set(dedup)))
        _append(store,db,request,action_id,revision=revision)
        return _correction(store,db,action_id,binding)

def register_candidates(store,db,revision,identifiers,task,activation='candidate'):
    context=current(db,revision)
    if context is None or not identifiers:return dict(activated_ids=[],activation_blocked_ids=[])
    selected=sorted(set(identifiers));blocked=[]
    if activation=='active':
        state=_states(db,dict(revision=revision))
        blocked=[identifier for identifier in selected if state[identifier]['status'] in ('quarantined','disabled') or
            state[identifier].get('ground_truth_blocked')]
        selected=[identifier for identifier in selected if state[identifier]['status']=='candidate' and
            not state[identifier].get('ground_truth_blocked')]
    if selected:
        _append(store,db,dict(kind='candidate' if activation=='candidate' else 'contribution',
            phase=context['phase'],policy_identity=context['policy_identity'],status=activation,ids=selected,
            reason='model_predicted_normal_pending_admission' if activation=='candidate' else 'model_predicted_normal_immediate_use',
            evidence=[],authority='predictions_only'),('candidate:' if activation=='candidate' else 'contribution:')+task,revision=revision)
    return dict(activated_ids=selected if activation=='active' else [],activation_blocked_ids=blocked)

def transition(store,ids,status,reason,evidence,*,phase,policy_identity,action_id,authority='predictions_only',source_provenance=None):
    phase=normalize_phase(phase);policy_identity=_policy(policy_identity)
    if status not in STATES:raise ValueError('Unknown reference contribution state')
    _text(reason,'reason');_text(action_id,'action ID')
    if (not isinstance(ids,(list,tuple)) or not ids or any(not isinstance(i,str) or not i for i in ids) or
            len(set(ids))!=len(ids)):
        raise ValueError('Reference state changes require unique contribution IDs')
    if (not isinstance(evidence,list) or not evidence or any(not isinstance(i,str) or not i.strip() for i in evidence)):
        raise ValueError('Reference state changes require prediction evidence IDs')
    if authority!='predictions_only':raise ValueError('Reference state changes cannot use GT or private-answer authority')
    request=dict(kind='transition',ids=sorted(ids),status=status,reason=reason,evidence=list(evidence),
        phase=phase,policy_identity=policy_identity,authority=authority)
    if source_provenance is not None:
        if not isinstance(source_provenance,dict):raise ValueError('Reference transition provenance must be an object')
        digest(source_provenance)
        request['source_provenance']=deepcopy(source_provenance)
    with store.connection() as db:
        db.begin()
        old=db.select('governance_events', ('revision','value'), where=lambda row: row['action_id']==action_id).fetchone()
        if old:
            value=json.loads(old[1])
            if (value.get('revision') != old[0] or value.get('action_id') != action_id):
                raise FrozenCodeChanged('Reference state action changed')
            return value
        maximum=db.maximum('commits', 'revision')
        context=current(db,maximum)
        if not context or context['phase'] != phase:
            raise ValueError('Reference state change does not match the current phase and frozen policy')
        state=_states(db,dict(revision=maximum))
        for identifier in ids:
            if identifier not in state:raise ValueError('Reference contribution is outside this store')
            previous=state[identifier]['status']
            if state[identifier].get('ground_truth_blocked') and status in ('candidate','active'):
                raise ValueError('GT-corrected anomalous references cannot be restored by prediction-only maintenance')
            if previous=='disabled' and status!='disabled':raise ValueError('Disabled references cannot be reactivated')
            if previous=='quarantined' and status=='active':
                raise ValueError('Quarantined references must return to candidate before admission')
            if previous=='active' and status=='candidate':
                raise ValueError('Active references must be quarantined before a new admission')
        return _append(store,db,request,action_id)

