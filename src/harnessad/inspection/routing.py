from collections import defaultdict
import json
from pathlib import Path
from harnessad.core.json_store import JsonStore

from harnessad.core.common import digest
from harnessad.core.data import category_keys, same_source, source_aliases

FAMILIES = frozenset({'anomalydino', 'anomalyvfm'})
METHODS = {'anomalydino':'normal_patch_reference_bank','anomalyvfm':'learned_feature_map'}

def require_family(family):
    if not isinstance(family,str) or family not in FAMILIES:
        raise ValueError('Unsupported detector family; supported: anomalydino, anomalyvfm')
    return family

def validate_assets(assets):
    if not isinstance(assets,dict):
        raise ValueError('Detector assets must be an object')
    for asset in assets.values():
        if not isinstance(asset,dict):raise ValueError('Detector asset must be an object')
        require_family(asset.get('family'))
    return assets

def applicability_error(asset, config, sample, *, allow_unselected=False):
    if asset.get('family') not in FAMILIES: return 'Unknown detector family'
    from harnessad.workflows.normal_regions import inference_isolation_error
    error = inference_isolation_error(asset, config.get('dataset_isolation', {}), sample['source'])
    if error: return error
    allowed = {str(item).strip().casefold() for item in asset.get('allowed_sources', []) if isinstance(item, str)}
    if not (source_aliases(sample['source']) & allowed): return 'Detector source mismatch; no fallback allowed'
    if asset.get('bank_format')=='online_normal_references_v1' and not config.get('_online_task') and not allow_unselected:
        return 'Visual memory category has not been selected'
    if asset.get('category') and str(asset['category']).strip().casefold() not in category_keys(sample):
        return 'Reference bank category mismatch'
    provenance = asset.get('provenance',{})
    if config['protocol']=='strict':
        if asset.get('strict_eligible') is False: return 'Historical adaptation asset is not eligible for strict evaluation'
        targets = {c.casefold() for c in config['target_categories']}
        for key in ('trained_categories','selection_categories','reference_categories'):
            if key not in provenance or not isinstance(provenance[key],list):
                return 'Strict provenance must enumerate training, selection and reference categories'
            if targets & {c.casefold() for c in provenance[key]}:
                return 'Target categories exposed to detector training/selection/reference bank'
        if provenance.get('target_labels_used_for_checkpoint_selection') is not False:
            return 'Strict detector selected on target labels or unknown selection provenance'
    if asset['family']=='anomalyvfm' and provenance.get('excluded_source') and not same_source(sample['source'], provenance['excluded_source']):
        return 'AnomalyVFM exclusion source mismatch'
    return None

def detector_catalog(config, sample, *, include_unselected=False):
    rows=[]
    for key,asset in config.get('assets',{}).items():
        error=applicability_error(asset,config,sample,allow_unselected=True) if include_unselected else applicability_error(asset,config,sample)
        if error is not None:continue
        prerequisite=(include_unselected and asset.get('bank_format')=='online_normal_references_v1' and not config.get('_online_task'))
        family=asset['family']
        provenance=asset.get('provenance') or {}
        loso=provenance.get('training_protocol')=='normal_region_loso_v1'
        isolated=family=='anomalyvfm' or loso
        row=dict(model_id=key,family=family,method=METHODS[family],
                 allowed_sources=asset['allowed_sources'],category=asset.get('category'),
                 mode=asset.get('mode','online'),asset_identity=digest(asset),
                 input_modality='RGB',
                 outputs=['continuous_heatmap','image_score'],calibrated_probability=False,
                 preference_rank=0 if isolated else 1,
                 training_exposure=('gradient_training_excluded_this_source' if isolated
                                    else 'target_source_may_be_included'))
        if prerequisite:row['availability']='requires_visual_category_selection_and_independent_references'
        if isolated:
            selected=provenance.get('target_labels_used_for_checkpoint_selection') is True
            row['checkpoint_selection']='target_development_labels' if selected else 'unspecified'
            row['strict_zero_shot_evaluation']=False
        adaptation = provenance.get('self_adaptation', {})
        if family == 'anomalyvfm' and any(same_source(sample['source'], source)
                                          for source in adaptation.get('training_sources', [])):
            row['training_exposure'] = 'target_source_prediction_pseudo_labels'
            if adaptation.get('selection_ground_truth_used'):
                row['checkpoint_selection'] = 'target_development_labels'
        if loso:
            row.update(checkpoint_selection='source_only', dataset_training_isolated=True,
                       training_exposure='training_selection_and_references_excluded_this_source',
                       excluded_source=provenance['excluded_source'],
                       training_fold_identity=provenance['training_fold_identity'])
        rows.append(row)
    rows.sort(key=lambda row:(row['preference_rank'],row['model_id']))
    return rows

def paper_detector_catalog(config, samples, *, store=None):
    from harnessad.models.online_memory import PROTOCOL, lineage

    cards = {}
    context = config.get('_online_task')
    for image_id, sample in samples.items():
        for card in detector_catalog(config, sample):
            model_id = card['model_id']
            entry = cards.setdefault(model_id, dict(card, view_availability={}))
            availability = 'available'
            if context and config['assets'][model_id].get('bank_format') == PROTOCOL:
                references = store.reference_metadata(context['snapshot'], context['category']['id'], lineage(sample))
                if not references:
                    availability = 'no_independent_references'
            entry['view_availability'][image_id] = availability

    for card in cards.values():
        by_view = card['view_availability']
        for image_id in samples:
            by_view.setdefault(image_id, 'not_applicable')
        count = sum(value == 'available' for value in by_view.values())
        if count == len(samples):
            card['availability'] = 'available'
        elif count:
            card['availability'] = 'available_for_some_views'
        else:
            card['availability'] = 'no_independent_references'
    return sorted(cards.values(), key=lambda row: (row['preference_rank'], row['model_id']))

def episode_usage(folder):
    path = Path(folder)/'episode.json' if folder else None
    if not path or not path.is_file():
        return dict(trace_available=False,catalog_recorded=False,catalog=[],calls=[],executions=[],execution_receipts=[])
    db = JsonStore(path, readonly=True)
    try:
        rows = ((kind, json.loads(raw)) for kind, raw in db.select('events', ('kind','value'),
            where=lambda row: row['kind'] in ('detector_catalog','detector_selection','detector_observation','tool_result','detector_execution'), order=('seq',)))
        from harnessad.core.execution_events import execution_events
        return observed_usage(rows, execution_events(Path(folder)), historical_tools=True)
    finally: db.close()

def observed_usage(rows, receipts, *, historical_tools=False, historical_receipts=()):
    catalog,starts,observations,legacy,executions = [],{},[],[],[]
    recorded = False
    for kind,value in rows:
        if kind=='detector_catalog':
            catalog=value['models'];recorded=True
        elif kind=='detector_selection': starts[value['attempt_id']]=value
        elif kind=='detector_observation':
            observations.append({key: item for key, item in value.items() if key != 'score_fact'})
            starts.pop(value['attempt_id'],None)
        elif kind=='detector_execution':executions.append(value)
        elif historical_tools and value.get('action',{}).get('name')=='detect':
            result=value['result']
            try:args=json.loads(value['action']['arguments'])
            except (TypeError,ValueError):continue
            if not isinstance(args,dict) or not {'image_id','model_id'} <= set(args):continue
            legacy.append(dict(model_id=args['model_id'],image_id=args['image_id'],reason=args.get('reason'),
                family=result.get('model_family'),asset_identity=result.get('asset_identity'),
                status=result['status'],seconds=None,image_score=result.get('image_score'),
                error=result.get('message'),mode='unknown',telemetry='legacy_tool_result'))
    if observations or starts:
        calls=observations+[dict(v,status='unfinished',seconds=None) for v in starts.values()]
    else: calls=legacy
    inherited=[dict(event['value'],execution_origin='historical',source_receipt=event['receipt_ref'])
               for event in historical_receipts]
    return dict(trace_available=True,catalog_recorded=recorded,catalog=catalog,calls=calls,
        executions=executions+inherited+[event['value'] for event in receipts],
        execution_receipts=[event['receipt_ref'] for event in receipts])

def successful_calls(row):
    usage=row.get('detector_usage')
    if usage is None: usage=episode_usage(row.get('episode'))
    return [c for c in usage.get('calls',[]) if c.get('status')=='ok' and
            c.get('family') in FAMILIES and c.get('asset_identity')]

def routing_support(entry, support):
    routing=entry.get('routing')
    if not isinstance(routing,dict) or set(routing)!={'prefer','alternatives'}:
        raise ValueError('Detector routing needs prefer and alternatives family lists')
    for key in ('prefer','alternatives'):
        values=routing[key]
        if not isinstance(values,list) or any(not isinstance(v,str) for v in values) or len(values)!=len(set(values)) or set(values)-FAMILIES:
            raise ValueError('Routing may name only registered detector families')
    if not routing['prefer'] or set(routing['prefer']) & set(routing['alternatives']):
        raise ValueError('Routing needs a preferred family and distinct alternatives')
    observed=[];eligible=True
    for family in routing['prefer']+routing['alternatives']:
        def relevant(row):
            if entry['action']!='retire': return successful_calls(row)
            usage=row.get('detector_usage')
            if usage is None: usage=episode_usage(row.get('episode'))
            return [c for c in usage.get('calls',[]) if c.get('status') in ('ok','error') and c.get('asset_identity')]
        cases=[row for row in support if any(c.get('family')==family for c in relevant(row))]
        objects={r['object_id'] for r in cases}
        categories={r.get('canonical_category',r['category']).strip().casefold() for r in cases}
        versions=sorted({c['asset_identity'] for row in cases for c in relevant(row) if c.get('family')==family})
        observed.append(dict(family=family,asset_identities=versions,independent_objects=len(objects),categories=len(categories)))
        if family in routing['prefer']:
            eligible &= len(objects)>=2 and len(categories)>=2
        elif entry['action']!='retire': eligible &= bool(cases)
    return bool(eligible),dict(families=observed,
        interpretation='Observed calls in full-agent pipelines, not isolated detector accuracy or causal superiority.')

def summarize_routing(records):
    from harnessad.assessment.evaluation import metrics
    by_category=defaultdict(lambda:dict(images=0,trace_unavailable=0,no_detector=0,combinations=defaultdict(list),families=defaultdict(lambda:dict(calls=0,errors=0,unfinished=0,rows={},seconds=[],versions=set()))))
    matched=defaultdict(int)
    for row in records:
        key=row.get('source','unknown')+'/'+row.get('canonical_category',row.get('category','unknown'))
        group=by_category[key];group['images']+=1
        usage=row.get('detector_usage')
        if usage is None: usage=episode_usage(row.get('episode'))
        if not usage.get('trace_available'):
            group['trace_unavailable']+=1
            continue
        calls=usage.get('calls',[])
        if not calls: group['no_detector']+=1
        observed=set();frames=defaultdict(set)
        for call in calls:
            family=call.get('family') or 'unknown'
            item=group['families'][family];item['calls']+=1
            item['errors']+=int(call.get('status')=='error')
            item['unfinished']+=int(call.get('status')=='unfinished')
            item['rows'][row['id']]=row
            if call.get('asset_identity'): item['versions'].add(call['asset_identity'])
            if isinstance(call.get('seconds'),(float,int)): item['seconds'].append(call['seconds'])
            if call.get('status')=='ok':
                observed.add(family)
                if call.get('image_id'): frames[call['image_id']].add(family)
        group['combinations']['+'.join(sorted(observed)) or 'none'].append(row)
        for families in frames.values():
            if len(families)>1: matched['+'.join(sorted(families))]+=1
    output={}
    for key,group in by_category.items():
        families={}
        for family,item in group['families'].items():
            rows=list(item['rows'].values())
            families[family]=dict(calls=item['calls'],errors=item['errors'],unfinished=item['unfinished'],
                images=len(rows),asset_identities=sorted(item['versions']),
                mean_tool_seconds=sum(item['seconds'])/len(item['seconds']) if item['seconds'] else None,
                pipeline_metrics_when_called=metrics(rows))
        output[key]=dict(images=group['images'],trace_unavailable=group['trace_unavailable'],no_detector=group['no_detector'],
            families=families,pipeline_combinations={k:metrics(v) for k,v in group['combinations'].items()})
    return dict(by_category=output,same_input_multi_family_observations=dict(matched),
                interpretation='Selection-biased full-agent outcomes; raw scores are not comparable across detectors. '
                               'No uncalled model results, isolated detector BA or causal ranking are inferred.')

def compact_routing(summary):
    categories={}
    for key,group in summary['by_category'].items():
        families={}
        for name,item in group['families'].items():
            score=item['pipeline_metrics_when_called']
            families[name]=dict(calls=item['calls'],errors=item['errors'],unfinished=item['unfinished'],images=item['images'],
                pipeline_ba=score['mean_ba'],pipeline_coverage=score['coverage'],mean_tool_seconds=item['mean_tool_seconds'],
                asset_versions=len(item['asset_identities']))
        categories[key]=dict(images=group['images'],trace_unavailable=group['trace_unavailable'],no_detector=group['no_detector'],families=families)
    return dict(by_category=categories,same_input_multi_family_observations=summary['same_input_multi_family_observations'],
                interpretation=summary['interpretation'])
