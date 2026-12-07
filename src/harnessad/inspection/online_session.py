from copy import deepcopy
from pathlib import Path
import tempfile
import numpy as np
from PIL import Image
from harnessad.core.common import FrozenCodeChanged,digest,immutable_json,read_json,resolve,sha,write_json
from harnessad.core.data import same_source
from harnessad.core.managed_runtime import managed
from harnessad.models.online_memory import ReferenceStore,backbone_identity,lineage,settings,PROTOCOL

class OnlineSession:
    def __init__(self,config,sample,episode,snapshot):
        self.config=config;self.sample=sample;self.episode=episode;self.options=settings(config)
        self.asset=next(a for a in config['assets'].values() if a['family']=='anomalydino')
        self.store=ReferenceStore(self.options['store'],backbone_identity(self.asset));self.snapshot=snapshot
        if not managed():
            self.store.verify_snapshot(snapshot)
        self.state=episode.state()
        self.reference_snapshot=snapshot
        diagnostic=config.get('_diagnostic_execution') or {}
        if diagnostic.get('reference_mode')=='frozen_initial':
            frozen=diagnostic.get('initial_snapshot')
            if not frozen or frozen['revision']>snapshot['revision']:
                raise ValueError('A diagnostic reference cutoff must precede the task snapshot')
            self.store.verify_snapshot(frozen);self.reference_snapshot=frozen
            from harnessad.inspection.reference_phase import enabled as governance_enabled
            if governance_enabled(config) and self.store.governance(frozen) is None:
                with self.store.connection() as db:
                    old=db.select('contributions', ('id',), where=lambda row: row['revision']<=frozen['revision'], limit=1).fetchone()
                if old:
                        raise FrozenCodeChanged('Governed diagnostic cannot query an unreviewed legacy reference snapshot')

    def context(self):
        return dict(snapshot=self.reference_snapshot,task_snapshot=self.snapshot,
            category=self.state['online_category'],store=str(self.store.root))

    def references(self,sample):
        category=(self.state or {}).get('online_category')
        return self.store.references(self.reference_snapshot,category['id'],lineage(sample)) if category else []

    def select(self,executor,args):
        from harnessad.models.visual_categories import enabled
        if enabled(self.config):
            from harnessad.inspection.visual_category_session import execute
            return execute(self,executor,'select_memory_category',args)
        category=self.store.category(self.snapshot,args.get('category_id'),args.get('name'),args.get('description',''))
        state=self.state;prior=state.get('online_category')
        if prior and prior!=category:raise ValueError('A task category cannot change after detector evidence; start a new task to revise it')
        if 'category_selection' not in state:
            try:
                self.store.category(self.snapshot,category_id=category['id'])
            except ValueError:
                mode = 'create'
            else:
                mode = 'reuse'
            state['category_selection'] = dict(mode=mode, representatives=[])
        state['online_category']=category;self.episode.checkpoint(state)
        self.config['_online_task']=self.context()
        from harnessad.inspection.routing import detector_catalog
        dino=next(k for k,a in self.config['assets'].items() if a['family']=='anomalydino')
        results=[];images=[]
        for root in executor.roots:
            sample=executor.root_samples[root]
            vfms=[m for m in detector_catalog(self.config,sample) if m['family']=='anomalyvfm'
                  and same_source(self.config['assets'][m['model_id']].get('provenance',{}).get('excluded_source'), sample['source'])]
            if len(vfms)!=1:raise ValueError('Exactly one matching source-excluded VFM is required for each view')
            for model in [vfms[0]['model_id']]+([dino] if self.references(sample) else []):
                existing=next((o for o in self.state.get('online_observations',[]) if o['image_id']==root and o['model_id']==model),None)
                if existing:
                    results.append({k:v for k,v in existing.items()
                        if k not in ('reference_query','attempt_id','requested_model_id','score_fact')})
                    images.append(existing['overlay_id'])
                    continue
                value=executor.execute('detect',dict(image_id=root,model_id=model,reason='Required source-excluded or independent category evidence'))
                results.append(value);images.extend(value.get('images',[]))
        return dict(category=category,memory_snapshot=self.snapshot,reference_snapshot=self.reference_snapshot,observations=results,images=images,
            dino_status='available' if any(o.get('model_family')=='anomalydino' or o.get('family')=='anomalydino' for o in results) else 'no_independent_references',
            note='Category selection is visual. Scores are not calibrated probabilities. Use per-view model evidence before submission.')

    def publish(self,final,extractor=None):
        from harnessad.models.online_features import category_scope
        import fcntl
        category=self.state['online_category']['id']
        locks=self.store.root/'category_locks';locks.mkdir(exist_ok=True)
        with (locks/(category+'.lock')).open('a') as lock,category_scope(category):
            fcntl.flock(lock,fcntl.LOCK_EX)
            return self._publish(final,extractor)

    def _publish(self,final,extractor=None):
        from harnessad.models.online_features import extract
        from harnessad.inspection.reference_admission import enabled as governed,effective_policy,candidate_evidence,maintain,quarantine_conflicts
        from harnessad.inspection.reference_build import build_plan, finish_build
        started=__import__('time').monotonic()
        extractor=extractor or extract;state=self.state;category=state['online_category']
        governance=None
        reviewed=effective_policy(self.config)['mode']=='reviewed'
        if governed(self.config):
            governance=self.store.governance(self.snapshot)
            current=self.store.governance(self.store.snapshot())
            if not governance or not current or governance['phase']!=current['phase']:
                raise FrozenCodeChanged('Reference phase or policy changed while inspection was in progress')
            governance=current
        if managed():
            task = self.episode.folder.name
            binding = f'{task}:prediction'
        else:
            task = digest([read_json(self.episode.folder/'identity.json'),self.sample['id']])
            binding = digest(dict(final=final,category=category,snapshot=self.snapshot))
        plan = build_plan(self, final, task, binding)
        prior=self.store.committed(task,binding)
        if prior:
            reference = finish_build(self, plan, prior)
            if governance and reviewed:
                quarantine_conflicts(self.store,self.config,self.sample,self.episode,state,final,prior,task+':'+binding)
                maintain(self.store,self.config,category['id'],task+':'+binding,as_of=prior['revision'])
            return prior, reference
        from harnessad.models.reference_policy import version_provenance
        source_version=version_provenance(self.config,
            component_version=self.config.get('_paper_policy_identity'))
        transaction=dict(store=str(self.store.root),task=task,binding=binding)
        contributions=[];receipts=[];reviews=[];origins=[]
        for view_index, (view, planned) in enumerate(zip(final['views'], plan['views']), 1):
            root=self.episode.get(planned['root_image_id'],'image')
            pass
            boxes=planned['boxes'];coverage=planned['coverage']
            source_provenance=dict(source_version,operation='prediction_reference_publication',
                task_id=self.sample['id'],view_id=planned['view_id'],root_image_id=root['id'],
                pixel_sha256=planned['pixel_sha256'],image_sha256=planned['image_sha256'],regions=deepcopy(boxes),
                excluded_boxes=deepcopy(planned['excluded_boxes']),task_snapshot=deepcopy(self.snapshot),
                reference_snapshot=deepcopy(self.reference_snapshot),transaction=transaction,
                episode_identity=task if managed() else digest(read_json(self.episode.folder/'identity.json')))
            receipt=dict(root_image_id=root['id'],judgment=view['judgment'],boxes=boxes,coverage=coverage,
                contribution_id=planned['contribution_id'],source_provenance=source_provenance)
            if not boxes:
                receipts.append(dict(receipt,status='no_safe_patch',skip_reason=planned['skip_reason']));continue
            contribution_id=planned['contribution_id']
            metadata=([self.sample]+self.sample.get('views',[]))[state['roots'].index(root['id'])]
            admission=(candidate_evidence(self.config,self.episode,state,final,view,boxes,
                source=metadata.get('source',self.sample['source']),governance=governance)
                if governance and reviewed else None)
            folder=self.store.root/'features'/contribution_id;folder.mkdir(parents=True,exist_ok=True)
            import fcntl
            with (folder/'.write.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                data=folder/'features.npz';manifest=folder/'receipt.json'
                if manifest.exists():
                    feature_status='reused'
                    try:
                        value=read_json(manifest)
                    except (OSError,ValueError,TypeError,KeyError) as exc:
                        raise FrozenCodeChanged('Memory feature manifest is unreadable') from exc
                else:
                    feature_status='new'
                    rgb=self.episode.array(root['id'])
                    extract_asset = self.asset
                    jobs = None
                    if managed():
                        extract_asset = dict(self.asset, _managed_output=self.config['_managed_output'],
                            _managed_task_number=self.config['_managed_task_number'],
                            _managed_tool_number='memory', _managed_view_number=view_index)
                        jobs = self.store.root.parent / 'jobs'
                        jobs.mkdir(parents=True, exist_ok=True)
                    with tempfile.TemporaryDirectory(prefix='online-clean-rgb-', dir=jobs) as tmp:
                        images=[]
                        for index,(x1,y1,x2,y2) in enumerate(boxes):
                            path=Path(tmp)/(str(index)+'.png');Image.fromarray(rgb[y1:y2,x1:x2]).save(path);images.append(path)
                        features,geometry=extractor(extract_asset,images)
                    features=np.asarray(features,dtype='float32')
                    if features.ndim!=2 or not len(features) or not np.isfinite(features).all():raise ValueError('Invalid reference feature extraction')
                    norm=np.linalg.norm(features,axis=1,keepdims=True)
                    if (norm<=0).any():raise ValueError('Zero reference features')
                    temporary=folder/('features-'+__import__('uuid').uuid4().hex+'.npz')
                    np.savez_compressed(temporary,features=features/norm);temporary.replace(data)
                    value=dict(id=contribution_id,path=str(data),sha256=None if managed() else sha(data),
                        count=len(features),lineage=lineage(self.sample),
                        pixel_sha256=metadata.get('pixel_sha256'),source=self.sample['source'],stage=self.sample.get('split'),view=metadata['id'],geometry=geometry,
                        regions=boxes,prediction=view['judgment'],excluded_boxes=view['boxes'],origin='model_predicted_normal_not_ground_truth',
                        backbone=self.store.identity['backbone'],decision_policy=final['decision_receipt']['policy_identity'],
                        visual_source=dict(path=str(root['path']),sha256=None if managed() else sha(root['path'])),
                        visual_category_verified=self.options.get('category_protocol')=='visual_v2',
                        source_provenance=source_provenance)
                    if admission is not None:value['admission']=admission
                    value['identity']=digest(value)
                    immutable_json(manifest,value)
            contributions.append(value);receipts.append(dict(receipt,status='features_prepared',features=value['count'],
                feature_status=feature_status))
            origins.append(dict(contribution_id=value['id'],source_provenance=deepcopy(value.get('source_provenance'))))
            if admission is not None:
                reviews.append(dict(contribution_id=contribution_id,category_id=category['id'],admission=admission))
        receipt=dict(views=receipts,reference_features=sum(v['count'] for v in contributions),
            reference_build_plan_identity=plan['identity'],
            input_snapshot=self.snapshot,reference_snapshot=self.reference_snapshot,
            memory_seconds=__import__('time').monotonic()-started,authority='predictions_only_no_answers',
            source_provenance=dict(source_version,operation='prediction_reference_commit',task_id=self.sample['id'],
                task_snapshot=deepcopy(self.snapshot),reference_snapshot=deepcopy(self.reference_snapshot),
                transaction=transaction),contribution_origins=origins)
        if 'paper_memory' in self.config:
            receipt['visual_memory'] = [view['visual_memory'] for view in plan['views']]
        if governance:
            receipt.update(reference_governance={key:governance[key] for key in ('phase','policy_identity')},
                admission_mode='reviewed' if reviewed else 'immediate')
            if reviewed:receipt['admission_reviews']=reviews
        if governance and not reviewed:
            receipt=self.store.commit(task,binding,category,contributions,receipt,activation='active')
        else:receipt=self.store.commit(task,binding,category,contributions,receipt)
        reference = finish_build(self, plan, receipt)
        if governance and reviewed:
            quarantine_conflicts(self.store,self.config,self.sample,self.episode,state,final,receipt,task+':'+binding)
            maintain(self.store,self.config,category['id'],task+':'+binding,as_of=receipt['revision'])
        return receipt, reference
