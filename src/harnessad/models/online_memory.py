from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from collections import OrderedDict
import json
import os
from pathlib import Path
from harnessad.core.json_store import JsonStore, SCHEMAS
from threading import RLock
import uuid
import numpy as np
from harnessad.core.common import FrozenCodeChanged, digest, encoded, immutable_json, read_json, resolve, sha, write_json
from harnessad.core.managed_runtime import managed

PROTOCOL='online_normal_references_v1'
PREPROCESS='dinov2_vits14_short448_floor14_v1'
REFERENCE_QUERY_PROTOCOL='reference_query_receipt_v1'
_REFERENCE_QUERIES=ContextVar('host_reference_queries',default=None)
_SNAPSHOTS=OrderedDict()
_SNAPSHOT_LOCK=RLock()

def _snapshot_signature(database):
    signatures=[]
    for path in (Path(database),):
        try:
            stat=path.stat()
            signature=(stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns)
            signatures.append(signature+(stat.st_ctime_ns,))
        except FileNotFoundError:signatures.append(None)
    return (os.getpid(),*signatures)

@contextmanager
def capture_reference_queries():
    receipts=[];token=_REFERENCE_QUERIES.set(receipts)
    try:yield receipts
    finally:_REFERENCE_QUERIES.reset(token)

def enabled(config):
    return config.get('online_reference_bank',{}).get('enabled',False) is True

def settings(config):
    value=config.get('online_reference_bank',{})
    if not enabled(config):return None
    if set(value)-{'enabled','store','crop_size','minimum_crop','reference_block','comparison_revision','governance','construction_limits','category_protocol'}:
        raise ValueError('Unknown online reference setting')
    if value.get('category_protocol','legacy') not in ('legacy','visual_v2'):raise ValueError('Unknown category protocol')
    governance=value.get('governance',{})
    if governance is not False and (not isinstance(governance,dict) or set(governance)-{'enabled'} or type(governance.get('enabled',False)) is not bool):
        raise ValueError('Invalid reference governance configuration')
    for field,default in (('crop_size',128),('minimum_crop',14),('reference_block',2048)):
        n=value.get(field,default)
        if type(n) is not int or n<1:raise ValueError('Invalid online reference size')
    if value.get('minimum_crop',14)>value.get('crop_size',128):raise ValueError('Invalid clean crop bounds')
    if not value.get('store'):raise ValueError('Online references require an explicit persistent store')
    assets=config.get('assets',{})
    dino=[a for a in assets.values() if a.get('family')=='anomalydino']
    if len(dino)!=1 or dino[0].get('bank_format')!=PROTOCOL or any(k in dino[0] for k in ('bank','bank_dir','receipts')):
        raise ValueError('Online inspection needs one backbone-only DINO asset; existing banks cannot seed it')
    if not any(a.get('family')=='anomalyvfm' for a in assets.values()):raise ValueError('Online inspection requires source-excluded VFM assets')
    from harnessad.models.reference_policy import policy as construction_policy
    construction=construction_policy(config)
    return dict(value,crop_size=construction['crop_size'],minimum_crop=construction['minimum_crop'],reference_block=value.get('reference_block',2048))

def backbone_identity(asset):
    if managed():
        return str(resolve(asset['backbone']))
    return digest(dict(backbone=str(resolve(asset['backbone'])),files=asset.get('files',{}),preprocess=PREPROCESS))

def lineage(sample):
    keys=set(sample.get('host_lineage',[]))
    for view in [sample]+sample.get('views',[]):
        if view.get('pixel_sha256'):
            keys.add('pixels:'+view['pixel_sha256'])
        keys.add('object:'+sample.get('source','')+':'+sample['object_id'])
    return sorted(keys)

class ReferenceStore:
    immutable_source=False

    def __init__(self,path,backbone):
        self.root=resolve(path);self.root.mkdir(parents=True,exist_ok=True);self.database=self.root/'references.json'
        with self.connection() as db:
            db.begin()
            row=db.select('meta', ('value',), where=lambda row: row['key']=='identity').fetchone()
            if row is None:
                value=dict(protocol=PROTOCOL,backbone=backbone,store_id=uuid.uuid4().hex)
                db.insert('meta', ('identity',encoded(value)))
            else:value=json.loads(row[0])
            if not managed() and (value['protocol']!=PROTOCOL or value['backbone']!=backbone):
                raise FrozenCodeChanged('Reference store backbone/preprocessing identity changed')
            self.identity=value

    @contextmanager
    def connection(self):
        db=JsonStore(self.database, readonly=self.immutable_source)
        try:
            yield db
            if db.in_transaction:db.commit()
        except BaseException:
            if db.in_transaction:db.rollback()
            raise
        finally:db.close()

    def snapshot(self,revision=None):
        if revision is not None and (type(revision) is not int or revision<0):
            raise FrozenCodeChanged('Unknown memory snapshot')
        if managed():
            with self.connection() as db:
                db.begin()
                return self._snapshot_db(db, revision)
        signature=_snapshot_signature(self.database)
        key=(str(self.database),digest(self.identity),self.immutable_source,revision,signature)
        with _SNAPSHOT_LOCK:
            cached=_SNAPSHOTS.get(key)
            if cached is not None:
                _SNAPSHOTS.move_to_end(key)
                return deepcopy(cached)
        with self.connection() as db:
            db.begin()
            result=self._snapshot_db(db,revision)
        if _snapshot_signature(self.database)==signature:
            with _SNAPSHOT_LOCK:
                _SNAPSHOTS[key]=deepcopy(result)
                _SNAPSHOTS.move_to_end(key)
                while len(_SNAPSHOTS)>512:_SNAPSHOTS.popitem(last=False)
        return result

    def _snapshot_db(self,db,revision=None):
        maximum=db.maximum('commits', 'revision')
        n=maximum if revision is None else revision
        if type(n) is not int or not 0<=n<=maximum:raise FrozenCodeChanged('Unknown memory snapshot')
        if managed():
            return dict(store_id=self.identity['store_id'], backbone=self.identity['backbone'],
                        revision=n, identity=f'revision-{n}')
        commits=list(db.select('commits', ('revision','task','binding','value'), where=lambda row: row['revision']<=n, order=('revision',)))
        categories=list(db.select('categories', ('id','name','canonical','description','revision'), where=lambda row: row['revision']<=n, order=('id',)))
        contributions=list(db.select('contributions', ('id','category','revision','value'), where=lambda row: row['revision']<=n, order=('id',)))
        content=dict(categories=categories,contributions=contributions)
        from harnessad.models.reference_governance import events
        ledger=events(db,n)
        if ledger:content['governance_events']=ledger
        value=dict(store_id=self.identity['store_id'],backbone=self.identity['backbone'],revision=n,commits=digest(commits),content=digest(content))
        return dict(value,identity=digest(value))

    def verify_snapshot(self,snapshot):
        if managed():
            if not isinstance(snapshot, dict) or type(snapshot.get('revision')) is not int or snapshot['revision'] < 0:
                raise ValueError('Reference snapshot requires a revision')
            return snapshot
        if (not isinstance(snapshot, dict) or snapshot.get('store_id') != self.identity['store_id']
                or snapshot != self.snapshot(snapshot.get('revision'))):
            raise FrozenCodeChanged('Reference snapshot content or store identity changed')
        return snapshot

    def categories(self,snapshot,offset=0,limit=32,query=None):
        self.verify_snapshot(snapshot)
        if type(offset) is not int or offset<0:raise ValueError('Invalid category offset')
        with self.connection() as db:
            rows=list(db.select('categories', ('id','name','description'), where=lambda row: row['revision']<=snapshot['revision'], order=('canonical',)))
        directory_total=len(rows)
        matched=None
        if query:
            matched=[r for r in rows if query.casefold() in (r[1]+' '+r[2]).casefold()]
            if matched:rows=matched
        next_offset=offset+limit if offset+limit<len(rows) else None
        result=dict(categories=[dict(id=i,name=n,description=d) for i,n,d in rows[offset:offset+limit]],
            total=len(rows),directory_total=directory_total,next_offset=next_offset,
            browse_all_tool_call=dict(name='list_memory_categories',arguments=dict(offset=0)))
        if query:
            result['search']=dict(query=query,mode='literal_substring',matched_total=len(matched),
                showing_full_directory=not matched)
            if not matched:
                result['note']=('No literal query match. Showing the full frozen category directory; '
                    'this does not mean the reference bank is empty. Inspect candidate RGB representatives '
                    'and decide visual compatibility before creating a new category.' if directory_total else
                    'The frozen category directory is empty. A new visual category can be created from RGB.')
        if next_offset is not None:
            arguments=dict(offset=next_offset)
            if query:arguments['query']=query
            result['next_page_tool_call']=dict(name='list_memory_categories',arguments=arguments)
        return result

    def category(self,snapshot,category_id=None,name=None,description=''):
        self.verify_snapshot(snapshot)
        if bool(category_id)==bool(name):raise ValueError('Select an existing category ID or propose one name')
        if category_id:
            with self.connection() as db:row=db.select('categories', ('id','name','description'), where=lambda row: row['id']==category_id and row['revision']<=snapshot['revision']).fetchone()
            if row is None:raise ValueError('Category is outside the task snapshot')
            return dict(id=row[0],name=row[1],description=row[2])
        if not isinstance(name,str) or not name.strip() or len(name)>160 or not isinstance(description,str) or len(description)>2000:raise ValueError('Invalid visual category')
        canonical=' '.join(name.split()).casefold();identity=digest(['visual_category',canonical])[:24]
        return dict(id=identity,name=' '.join(name.split()),description=description)

    def ensure_phase(self,phase,policy_identity,*,action_id=None):
        from harnessad.models.reference_governance import ensure_phase
        return ensure_phase(self,phase,policy_identity,action_id=action_id)

    def governance(self,snapshot):
        from harnessad.models.reference_governance import governance
        return governance(self,snapshot)

    def states(self,snapshot,category_id=None):
        from harnessad.models.reference_governance import states
        return states(self,snapshot,category_id)

    def list_contributions(self,snapshot,category_id=None):
        from harnessad.models.reference_governance import list_contributions
        return list_contributions(self,snapshot,category_id)

    def state_summary(self,snapshot):
        from harnessad.models.reference_governance import state_summary
        return state_summary(self,snapshot)

    def maintenance_result(self,action_id,binding=None):
        from harnessad.models.reference_governance import maintenance_result
        return maintenance_result(self,action_id,binding)

    def record_maintenance(self,action_id,binding,result,*,phase,policy_identity):
        from harnessad.models.reference_governance import record_maintenance
        return record_maintenance(self,action_id,binding,result,phase=phase,policy_identity=policy_identity)

    def development_correction(self,action_id,binding,withdraw_ids,additions,reason,evidence,*,policy_identity,phase='development',expected_snapshot=None):
        from harnessad.models.reference_governance import development_correction
        return development_correction(self,action_id,binding,withdraw_ids,additions,reason,evidence,
            policy_identity=policy_identity,phase=phase,expected_snapshot=expected_snapshot)

    def development_correction_result(self,action_id,binding=None):
        from harnessad.models.reference_governance import development_correction_result
        return development_correction_result(self,action_id,binding)

    def transition(self,ids,status,reason,evidence,*,phase,policy_identity,action_id,authority='predictions_only',source_provenance=None):
        from harnessad.models.reference_governance import transition
        return transition(self,ids,status,reason,evidence,phase=phase,policy_identity=policy_identity,
            action_id=action_id,authority=authority,source_provenance=source_provenance)

    def _reference_selection(self,snapshot,category_id,exclude=(),pool='all',*,verify_files):
        from harnessad.core.file_integrity import verify_file,IMMUTABLE_FILES
        self.verify_snapshot(snapshot);exclude=set(exclude);refs=[]
        if pool not in ('all','stable','online'):raise ValueError('Unknown reference query pool')
        state=self.states(snapshot,category_id);context=self.governance(snapshot)
        stable=set()
        if context and context.get('baseline_snapshot'):
            stable={identifier for identifier,value in self.states(context['baseline_snapshot']).items()
                if value['status']=='active'}
        elif context is None:
            stable=set(state)
        with self.connection() as db:
            from harnessad.models.visual_categories import effective_rows
            rows=[(encoded(row),) for row in effective_rows(db,snapshot) if row['category']==category_id]
        for raw, in rows:
            row=json.loads(raw)
            if state[row['id']]['status']!='active':continue
            if row.get('category_verified') is False:continue
            if verify_files and not managed() and row.get('category_verified') and row.get('visual_source'):
                try:verify_file(row['visual_source']['path'],row['visual_source']['sha256'],cache=IMMUTABLE_FILES)
                except FrozenCodeChanged as exc:raise FrozenCodeChanged('Verified category RGB changed') from exc
            if pool=='stable' and row['id'] not in stable:continue
            if pool=='online' and row['id'] in stable:continue
            if exclude.intersection(row['lineage']):continue
            path=Path(row['path'])
            if verify_files and not managed():
                try:verify_file(path,row['sha256'],cache=IMMUTABLE_FILES)
                except FrozenCodeChanged as exc:raise FrozenCodeChanged('Reference feature shard changed') from exc
            refs.append(dict(path=str(path),sha256=row.get('sha256'),count=row['count'],id=row['id']))
        return refs

    def reference_metadata(self,snapshot,category_id,exclude=(),pool='all'):
        return self._reference_selection(snapshot,category_id,exclude,pool,verify_files=False)

    def _reference_query(self,snapshot,category_id,exclude,pool,refs):
        value=dict(protocol=REFERENCE_QUERY_PROTOCOL,store=str(self.root),store_id=self.identity['store_id'],
            backbone=self.identity['backbone'],snapshot=deepcopy(snapshot),category_id=category_id,
            exclude=sorted(set(exclude)),pool=pool,
            references=[{k:row[k] for k in ('id','sha256','count')} for row in refs],
            feature_integrity_verified=not managed(),
            integrity_scope='reference_query' if managed() else 'verified_at_reference_query')
        if managed():
            return dict(value, identity=f'{category_id}/revision-{snapshot["revision"]}')
        return dict(value,identity=digest(value))

    def references(self,snapshot,category_id,exclude=(),pool='all'):
        exclude=tuple(exclude)
        refs=self._reference_selection(snapshot,category_id,exclude,pool,verify_files=True)
        capture=_REFERENCE_QUERIES.get()
        if capture is not None:capture.append(self._reference_query(snapshot,category_id,exclude,pool,refs))
        return refs

    def verify_reference_query(self,receipt,snapshot,category_id,exclude=(),pool='all'):
        try:
            if not isinstance(receipt,dict):
                raise ValueError('Reference receipt must be a JSON object')
            refs=self.reference_metadata(snapshot,category_id,exclude,pool)
            if 'execution' in receipt and not isinstance(receipt['execution'],dict):
                raise ValueError('Detector execution binding changed')
            return refs
        except (ValueError,TypeError,KeyError,AttributeError) as exc:
            raise FrozenCodeChanged('Reference query receipt changed or belongs to another query') from exc

    def committed(self,task,binding):
        with self.connection() as db:row=db.select('commits', ('binding','value'), where=lambda row: row['task']==task).fetchone()
        if row:
            if not managed() and row[0] != binding:
                raise FrozenCodeChanged('Reference task already committed with a different binding')
            return json.loads(row[1])
        return None

    def commit(self,task,binding,category,contributions,receipt,*,activation='candidate'):
        if activation not in ('candidate','active'):raise ValueError('Invalid initial reference activation')
        with self.connection() as db:
            db.begin()
            prior=db.select('commits', ('binding','value'), where=lambda row: row['task']==task).fetchone()
            if prior:
                if not managed() and prior[0] != binding:
                    raise FrozenCodeChanged('Reference task already committed with a different binding')
                saved=json.loads(prior[1])
                if not managed() and saved.get('activation','candidate')!=activation:
                    raise FrozenCodeChanged('Memory commit activation changed')
                return saved
            from harnessad.models.reference_governance import current
            maximum=db.maximum('commits', 'revision')
            context=current(db,maximum)
            declared=receipt.get('reference_governance') or {}
            if context and declared.get('phase')!=context['phase']:
                raise ValueError('Memory commit does not bind the current reference phase and policy')
            if context and activation=='active' and receipt.get('admission_mode')!='immediate':
                raise ValueError('Immediate activation requires its explicit prediction-only mode')
            cursor=db.insert('commits', (task,binding,'{}'), ('task','binding','value'));revision=cursor.lastrowid
            count=0;inserted=[]
            if contributions:
                canonical=' '.join(category['name'].split()).casefold()
                db.insert('categories', (category['id'],category['name'],canonical,category['description'],revision), ignore=True)
                for value in contributions:
                    added=db.insert('contributions', (value['id'],category['id'],revision,encoded(value)), ignore=True).rowcount
                    count+=added
                    if added:inserted.append(value['id'])
            from harnessad.models.reference_governance import register_candidates
            changes=register_candidates(self,db,revision,
                [value['id'] for value in contributions] if activation=='active' else inserted,task,activation)
            result=dict(receipt,status='committed',task=task,category=category,revision=revision,new_contributions=count)
            if context or activation!='candidate':result['activation']=activation
            if context and activation=='active':result.update(changes)
            db.update('commits', {'value':encoded(result)}, where=lambda row: row['revision']==revision)
        return result

    def fork(self,snapshot,target):
        self.verify_snapshot(snapshot);target=resolve(target);target.mkdir(parents=True,exist_ok=True)
        marker=target/'fork.json';binding=dict(parent=str(self.root),snapshot=snapshot,backbone=self.identity['backbone'])
        if marker.exists():
            pass
            existing=ReferenceStore(target,self.identity['backbone'])
            copied=existing.snapshot(snapshot['revision'])
            if (any((copied[k] != snapshot[k] for k in ('backbone', 'revision', 'commits', 'content')))):
                raise FrozenCodeChanged('Memory branch prefix changed')
            return existing
        if not (target/'references.json').exists():
            with self.connection() as source:
                source.begin()
                with JsonStore(target/'references.json') as dest:
                    for table in ('meta','categories','commits','contributions','governance_events'):
                        for row in source.select(table, SCHEMAS[table][0]):
                            dest.insert(table, row)
        fork=ReferenceStore(target,self.identity['backbone'])
        copied=fork.snapshot(snapshot['revision'])
        if any(copied[k]!=snapshot[k] for k in ('backbone','revision','commits','content')):
            raise FrozenCodeChanged('Unsealed memory branch differs from its parent snapshot')
        with fork.connection() as db:
            db.begin()
            for table in ('governance_events','contributions','categories','commits'):db.delete(table, where=lambda row: row['revision']>snapshot['revision'])
            identity=dict(self.identity,store_id=digest([snapshot['identity'],str(target)])[:32])
            db.update('meta', {'value':encoded(identity)}, where=lambda row: row['key']=='identity')
        immutable_json(marker,binding)
        return ReferenceStore(target,self.identity['backbone'])

def clean_rectangles(shape,boxes,size=128,minimum=14):
    h,w=shape[:2];boundaries={0,h};checked=[]
    for box in boxes:
        if len(box)!=4 or not np.isfinite(box).all():raise ValueError('Invalid anomaly bbox')
        if not 0<=box[0]<box[2]<=w or not 0<=box[1]<box[3]<=h:raise ValueError('Anomaly bbox outside original view')
        x1,y1=int(np.floor(box[0])),int(np.floor(box[1]));x2,y2=int(np.ceil(box[2])),int(np.ceil(box[3]))
        checked.append((x1,y1,x2,y2));boundaries.update((y1,y2))
    crops=[];covered=0;ys=sorted(boundaries)
    for top,bottom in zip(ys,ys[1:]):
        intervals=sorted((x1,x2) for x1,y1,x2,y2 in checked if y1<bottom and y2>top);start=0;safe=[]
        for left,right in intervals:
            if left>start:safe.append((start,left))
            start=max(start,right)
        if start<w:safe.append((start,w))
        for left,right in safe:
            for y in range(top,bottom,size):
                for x in range(left,right,size):
                    endx,endy=min(right,x+size),min(bottom,y+size)
                    if min(endx-x,endy-y)<minimum:continue
                    crops.append([x,y,endx,endy]);covered+=(endx-x)*(endy-y)
    return crops,dict(covered_pixels=covered,uncovered_pixels=h*w-covered,excluded_boxes=[list(b) for b in checked])

def nearest(query,shards,block=2048):
    query=np.asarray(query,dtype='float32');distance=np.full(len(query),np.inf,dtype='float32');total=0
    for shard in shards:
        path=Path(shard['path'])
        with np.load(path,allow_pickle=False) as archive:
            refs=archive['features']
            if refs.ndim!=2 or refs.shape[1]!=query.shape[1] or not np.isfinite(refs).all():raise ValueError('Invalid reference dimensions')
            for start in range(0,len(refs),block):distance=np.minimum(distance,np.maximum(0,1-(query@refs[start:start+block].T).max(axis=1)))
            total+=len(refs)
    if not total:raise ValueError('AnomalyDINO unavailable: no independent references in this category')
    return distance
