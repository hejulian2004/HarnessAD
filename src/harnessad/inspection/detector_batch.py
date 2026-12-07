import json
import subprocess
from harnessad.core.common import FrozenCodeChanged,digest,encoded
from harnessad.inspection.routing import applicability_error,require_family

def _verify(executor,value,root,model):
    if value.get('model_id')!=model or value.get('image_id')!=root:raise FrozenCodeChanged('Batch detector receipt attribution changed')
    try:
        for field in ('heatmap_id','valid_id','overlay_id'):
            item=executor.episode.get(value[field])
            if executor.episode.root_id(item)!=root:raise ValueError('Wrong root')
        heatmap=executor.episode.get(value['heatmap_id'])
        if heatmap.get('source_image_id')!=root or heatmap.get('model_id')!=model:raise ValueError('Wrong detector source')
    except (KeyError,ValueError,OSError) as exc:raise FrozenCodeChanged('Batch detector evidence changed') from exc

def plan(executor,args):
    model=args.get('model_id');asset=executor.config.get('assets',{}).get(model)
    if not asset:raise ValueError('Unknown detector model_id '+repr(model)+'; use an exact registered ID from '+repr(list(executor.config.get('assets',{}))))
    require_family(asset.get('family'));result=[]
    intents={json.loads(raw).get('key') for raw, in executor.episode.db.select('events', ('value',), where=lambda row: row['kind']=='detector_batch_child_intent')}
    for root in dict.fromkeys(executor.roots):
        sample=executor.root_samples[root];error=applicability_error(asset,executor.config,sample)
        if error:raise ValueError(error)
        item=executor.episode.get(root,'image')
        if item['display']!='rgb':raise ValueError('Batch detectors require owned original RGB')
        available=True
        from harnessad.models.visual_categories import enabled
        if (executor.online_session and 'paper_memory' in executor.config
                and asset.get('family') == 'anomalydino'):
            from harnessad.models.online_memory import lineage
            session = executor.online_session
            available = bool(session.store.reference_metadata(
                session.reference_snapshot, session.state['online_category']['id'], lineage(sample)))
        elif executor.online_session and enabled(executor.config):
            from harnessad.inspection.visual_category_session import availability_receipt
            receipt=availability_receipt(executor.online_session,root)
            if asset['family']=='anomalydino':available=receipt['available']
        child=dict(args,image_id=root);action=dict(name='detect',arguments=encoded(child));key='detect-view:'+digest(action)
        cached=executor.episode.cached_call(key,action)
        existing=next((o for o in (executor.runtime_state or {}).get('online_observations',[]) if o['model_id']==model and o['image_id']==root and o['input_scope']=='full_image'),None)
        if available and cached is None and existing is None and key in intents:
            raise FrozenCodeChanged('Batch detector call outcome is unknown; automatic repeat is blocked')
        result.append(dict(root=root,args=child,action=action,key=key,cached=cached,existing=existing,available=available))
    return result

def cost(executor,args):
    return sum(row['available'] and row['cached'] is None and row['existing'] is None for row in plan(executor,args))

def execute(executor,args):
    rows=plan(executor,args);views=[];images=[];new=0;reused=0;budget=getattr(executor,'detection_budget',None)
    for row in rows:
        root=row['root']
        if not row['available']:
            views.append(dict(image_id=root,model_id=args['model_id'],status='unavailable',reason='No independent verified category references in this task snapshot'));continue
        saved=row['cached']
        if saved:
            value=saved['result']
            if saved.get('detection_budget') and budget:
                snapshot=saved['detection_budget'];budget.validate_snapshot(snapshot)
                if snapshot['used_tools']>budget.data['used_tools']:budget.restore(snapshot)
            reused+=1
        elif row['existing']:
            value=dict({k:v for k,v in row['existing'].items() if k not in ('reference_query','attempt_id','requested_model_id','score_fact')},images=[row['existing']['overlay_id']],model_family=row['existing']['family'],status='ok');reused+=1
        else:
            prior=[json.loads(raw) for raw, in executor.episode.db.select('events', ('value',), where=lambda row: row['kind']=='detector_batch_child_intent', order=('seq',))]
            if any(v.get('key')==row['key'] for v in prior):raise FrozenCodeChanged('Batch detector call outcome is unknown; completed views are retained and unknown work is not automatically repeated')
            executor.episode.event('detector_batch_child_intent',dict(key=row['key'],action=row['action']))
            try:
                value=dict(executor.execute('detect',row['args']),status='ok');new+=1
            except (FrozenCodeChanged,):raise
            except (OSError,TimeoutError,subprocess.TimeoutExpired) as exc:raise FrozenCodeChanged('Batch detector call outcome is unknown; automatic retry is blocked') from exc
            except Exception as exc:
                from harnessad.transport.api import BudgetExceeded
                from harnessad.core.managed_runtime import UnknownRequestOutcome
                from harnessad.inspection.errors import DetectorInfrastructureError
                if isinstance(exc,(BudgetExceeded,UnknownRequestOutcome,DetectorInfrastructureError)):raise
                value=dict(image_id=root,model_id=args['model_id'],status='error',error=type(exc).__name__,message=str(exc)[:1000]);new+=1
            saved=dict(result=value,detection_budget=budget.snapshot() if budget else None)
            executor.episode.save_call(row['key'],row['action'],saved)
        if value.get('status','ok')=='ok':_verify(executor,value,root,args['model_id'])
        views.append(dict(value,cached=row['cached'] is not None or row['existing'] is not None))
        images.extend(value.get('images',[]))
    return dict(scope='all_original_views',original_view_count=len(executor.roots),registered_image_count=len(rows),model_id=args['model_id'],views=views,images=list(dict.fromkeys(images)),
        new_detector_calls=new,reused_views=reused,unavailable_views=sum(v.get('status')=='unavailable' for v in views),
        failed_views=sum(v.get('status')=='error' for v in views))
