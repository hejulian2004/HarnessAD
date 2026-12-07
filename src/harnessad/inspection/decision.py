from copy import deepcopy
import json
import math
from harnessad.core.common import FrozenCodeChanged,digest,read_json,resolve
from harnessad.core.prompt_templates import load_prompt

DEFAULT_EVIDENCE_POLICY = dict(
    heatmap_acceptance=load_prompt('detection/evidence_heatmap_acceptance.txt'),
    score_interpretation=load_prompt('detection/evidence_score_interpretation.txt'),
    conflict_reinspection=load_prompt('detection/evidence_conflict_reinspection.txt'),
    rgb_fallback=load_prompt('detection/evidence_rgb_fallback.txt'))
EVIDENCE_FIELDS = frozenset(DEFAULT_EVIDENCE_POLICY)
DEFAULT = dict(threshold_profiles={}, evidence_policy=DEFAULT_EVIDENCE_POLICY,
               conflict='localize_and_recheck', allow_rgb_fallback=True)
PROFILE_BINDING_FIELDS = ('family', 'asset_identity', 'score_contract', 'input_scope', 'category_id',
                          'reference_construction_identity', 'category_namespace_identity')
PROFILE_FIELDS = frozenset((*PROFILE_BINDING_FIELDS, 'threshold', 'threshold_profile_id'))
SCORE_CONTRACTS = {'anomalyvfm': 'anomalyvfm_image_head_sigmoid_v1',
                   'anomalydino': 'anomalydino_top_one_percent_nearest_mean_v1'}
PRECOMPUTED_SCORE_CONTRACT = 'registered_precomputed_image_score_v1'
REJECTIONS=('spatial_misalignment','unstructured_visual_mismatch','impossible_visual_correspondence')

def validate(value, *, allow_rgb_fallback=True):
    if (not isinstance(value,dict) or not set(DEFAULT)<=set(value) or
            set(value)-set(DEFAULT)-{'reference_admission','reference_construction'}):raise ValueError('Invalid decision component')
    if 'reference_admission' in value:
        from harnessad.inspection.reference_admission import validate as validate_admission
        validate_admission(value['reference_admission'])
    if 'reference_construction' in value:
        from harnessad.models.reference_policy import validate as validate_construction
        validate_construction(value['reference_construction'])
    if value['conflict'] != 'localize_and_recheck' or value['allow_rgb_fallback'] is not allow_rgb_fallback:
        raise ValueError('Decision evidence policy conflicts with the host submission contract')
    evidence = value['evidence_policy']
    if not isinstance(evidence, dict) or set(evidence) != EVIDENCE_FIELDS:
        raise ValueError('Decision evidence policy requires all four qualitative fields')
    from harnessad.core.prompt_language import english
    for field, text in evidence.items():
        if not isinstance(text, str) or not text.strip() or len(text) > 8000:
            raise ValueError('Decision evidence guidance requires nonempty bounded strings')
        english(text, 'Decision evidence policy ' + field)
    profiles = value['threshold_profiles']
    if not isinstance(profiles, dict):
        raise ValueError('Threshold profiles must be keyed by binding identity')
    for key, profile in profiles.items():
        validate_profile(profile)
        if key != profile_key(profile):
            raise ValueError('Threshold profile key does not match its binding')
    return value

def _identity(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)

def profile_key(profile):
    return digest({key: profile[key] for key in PROFILE_BINDING_FIELDS})

def validate_profile(profile):
    if not isinstance(profile, dict) or set(profile) != PROFILE_FIELDS:
        raise ValueError('Invalid threshold profile fields')
    family = profile['family']
    if family not in SCORE_CONTRACTS or profile['input_scope'] not in ('full_image', 'crop'):
        raise ValueError('Threshold profile requires a registered family and input scope')
    if profile['score_contract'] not in (SCORE_CONTRACTS[family], PRECOMPUTED_SCORE_CONTRACT):
        raise ValueError('Threshold profile has an unsupported score contract')
    if not _identity(profile['asset_identity']) or not _identity(profile['threshold_profile_id']):
        raise ValueError('Threshold profile requires frozen asset and profile identities')
    category = profile['category_id']
    if category is not None and (not isinstance(category, str) or not category.strip() or len(category) > 160):
        raise ValueError('Threshold profile category must be an exact registered ID')
    memory = (profile['reference_construction_identity'], profile['category_namespace_identity'])
    if (family == 'anomalydino' and not all(_identity(v) for v in memory) or
            family == 'anomalyvfm' and memory != (None, None)):
        raise ValueError('Threshold profile has incompatible reference construction or category namespace')
    threshold = profile['threshold']
    if type(threshold) not in (int, float) or not math.isfinite(threshold) or not 0 <= threshold <= (1 if family == 'anomalyvfm' else 2):
        raise ValueError('Threshold outside detector score range')
    return profile

def policy(config):
    value=deepcopy(config.get('decision',DEFAULT));path=resolve(config.get('policy_dir','.'))/'decision.json'
    if path.exists():value=read_json(path)
    if '_paper_threshold_profiles' in config:
        value['threshold_profiles'] = deepcopy(config['_paper_threshold_profiles'])
    return validate(value, allow_rgb_fallback='paper_memory' not in config)

def profile_binding(config, model_id, input_scope, category_id=None, decision=None):
    asset = config['assets'][model_id]
    family = asset['family']
    construction = namespace = None
    if family == 'anomalydino':
        from harnessad.models.online_memory import backbone_identity
        from harnessad.models.reference_policy import policy as construction_policy, validate_bounds
        options = config.get('online_reference_bank', {})
        if decision is None:
            construction_value = construction_policy(config)
        else:
            construction_value = decision.get('reference_construction', dict(guidance='',
                crop_size=options.get('crop_size',128), minimum_crop=options.get('minimum_crop',14)))
        construction = digest(validate_bounds(construction_value, config))
        namespace = digest(dict(category_protocol=options.get('category_protocol'),
            identity_rule='normalized_visual_category_name_v1',
            backbone=backbone_identity(asset) if 'backbone' in asset else digest(asset),
            bank_format=asset.get('bank_format')))
    contract = PRECOMPUTED_SCORE_CONTRACT if asset.get('mode') == 'precomputed' else SCORE_CONTRACTS[family]
    return dict(family=family, asset_identity=digest(asset), score_contract=contract, input_scope=input_scope,
                category_id=category_id, reference_construction_identity=construction,
                category_namespace_identity=namespace)

def validate_profile_construction(profile, config, decision=None):
    validate_profile(profile)
    binding = {key:profile[key] for key in PROFILE_BINDING_FIELDS}
    pass
    return profile

def score_context(config, model_id, score, scope, category_id=None):
    if type(score) not in (int, float) or not math.isfinite(score):
        raise ValueError('Detector classification requires a finite registered score')
    value = policy(config)
    binding = profile_binding(config, model_id, scope, category_id, value)
    candidates = [row for row in value['threshold_profiles'].values() if
        all(row[key] == binding[key] for key in PROFILE_BINDING_FIELDS if key != 'category_id') and
        row['category_id'] in (category_id, None)]
    selected = min(candidates, key=lambda row: row['category_id'] is None) if candidates else None
    threshold = selected['threshold'] if selected else None
    return dict(binding, score=score, threshold=threshold,
        classification=('uncalibrated' if threshold is None else 'anomalous' if score >= threshold else 'normal'),
        calibrated_probability=None, decision_identity=digest(value),
        threshold_profile_identity=digest(selected) if selected else None,
        threshold_profile_id=selected['threshold_profile_id'] if selected else None)

def instructions(config):
    evidence = policy(config)['evidence_policy']
    return load_prompt('detection/decision_evidence.txt').format(
        guidance='\n'.join(evidence[field] for field in DEFAULT_EVIDENCE_POLICY))

def delivered_image_ids(request, aliases=None):
    aliases = aliases or {}
    local = request.get('resource_aliases') or {}
    aliases = dict(aliases, **{entry['alias']: entry['resource_id'] for entry in local.get('entries', ())})
    visible = set()
    for message in request.get('messages', []):
        content = message.get('content')
        if not isinstance(content, list):
            continue
        for metadata, image in zip(content, content[1:]):
            if not isinstance(metadata, dict) or not isinstance(image, dict) or metadata.get('type') != 'text' or image.get('type') != 'image_url':
                continue
            try:
                record = json.loads(metadata.get('text', ''))
            except (ValueError, TypeError):
                continue
            if isinstance(record, dict) and isinstance(record.get('id'), str):
                visible.add(aliases.get(record['id'], record['id']))
    return visible

def visible_images(episode):
    from harnessad.inspection.resource_aliases import ResourceAliases
    aliases=ResourceAliases(episode)
    responses = {request_id for raw, in
                 episode.db.select('events', ('value',), where=lambda row: row['kind']=='model_response')
                 if (request_id := json.loads(raw).get('request_id'))}
    visible=set()
    for raw, in episode.db.select('events', ('value',), where=lambda row: row['kind']=='model_request', order=('seq',)):
        request = json.loads(raw)
        if request.get('request_id') in responses:
            visible.update(delivered_image_ids(request, aliases.reverse))
    return visible

def validate_view_localization(executor, args):
    from harnessad.inspection.submission_contract import reject, violation
    from harnessad.inspection.tools import box_checked
    from harnessad.models.visual_memory import normalize_anomaly_boxes

    paper = 'paper_memory' in executor.config
    errors = []
    submit_action = dict(tool='submit_inspection', instruction='Correct the indicated field using actual registered evidence, then resubmit all original views.')

    def add(rule, message, root=None, path=None, evidence=()):
        errors.append(violation(rule, message, root=root, path=path, actions=[submit_action], evidence=evidence))

    views = args.get('views')
    if (not isinstance(views, list) or any(not isinstance(view, dict) for view in views)
            or len(views) != len(executor.roots) or {view.get('root_image_id') for view in views} != set(executor.roots)):
        add('submission.all_original_views', 'A separate binary decision is required for every original view',
            path=['views'], evidence=executor.roots)
        reject(executor, args, errors)
    expected = set()
    fields = {'root_image_id', 'judgment', 'boxes', 'confidence'} if paper else {'root_image_id', 'judgment', 'boxes'}
    for index, view in enumerate(views):
        root = view['root_image_id']
        if set(view) != fields or view.get('judgment') not in ('normal', 'anomalous'):
            add('submission.binary_view', 'Invalid per-view decision', root, ['views', index])
            continue
        boxes = view['boxes']
        if not isinstance(boxes, list) or bool(boxes) != (view['judgment'] == 'anomalous'):
            add('submission.view_boxes', 'Each anomalous view needs at least one anomaly box. Normal views use an empty boxes list.',
                root, ['views', index, 'boxes'])
            continue
        shape = executor.episode.get(root, 'image')['shape']
        for position, box in enumerate(boxes):
            path = ['views', index, 'boxes', position]
            try:
                if paper:
                    normalize_anomaly_boxes([box], shape)
                else:
                    box_checked(box, shape)
            except (ValueError, TypeError):
                add('submission.box_geometry', 'Box outside the original image or invalid box', root, path)
                continue
            pair = (root, tuple(box))
            if paper and pair in expected:
                add('submission.duplicate_view_box', 'Report each anomaly box once per original view', root, path)
            expected.add(pair)
    reject(executor, args, errors)

    if paper and len(views) == 1 and views[0]['confidence'] != args['confidence']:
        add('submission.single_view_confidence', 'Single-view confidence must match the overall confidence',
            views[0]['root_image_id'], ['views', 0, 'confidence'])
    overall = 'anomalous' if any(view['judgment'] == 'anomalous' for view in views) else 'normal'
    if args['judgment'] != overall:
        add('submission.overall_judgment', 'Task judgment must agree with per-view diagnoses', path=['judgment'])
    proposed = {(finding['root_image_id'], tuple(finding['box'])) for finding in args['findings']}
    if proposed != expected or (paper and len(proposed) != len(args['findings'])):
        add('submission.findings_match', 'Provide exactly one finding with the same original view ID and coordinates for each anomaly box.',
            path=['findings'])
    reject(executor, args, errors)
    return views

def validate_submission(executor,args):
    from harnessad.inspection.submission_contract import violation,reject
    session=executor.online_session;episode=executor.episode;state=executor.runtime_state;category=state.get('online_category')
    paper = 'paper_memory' in executor.config
    errors=[]
    def add(rule,message,root=None,path=None,actions=(),evidence=()):
        errors.append(violation(rule,message,root=root,path=path,actions=actions,evidence=evidence))
    submit_action=dict(tool='submit_inspection',instruction='Correct the indicated field using actual registered evidence, then resubmit all original views.')
    from harnessad.models.visual_categories import enabled as visual_enabled
    visual_directory = visual_enabled(executor.config)
    if not category or args.get('category_id')!=category['id']:
        if paper and not visual_directory:
            add('submission.category_binding', 'Use the product category ID registered for this inspection',
                path=['category_id'], actions=[submit_action])
        else:
            add('submission.category_binding','First visually select a memory category and bind category_id',path=['category_id'],
                actions=[dict(tool='select_memory_category',instruction='Bind a visually supported category before detector inspection; use its exact returned ID.')])
        reject(executor,args,errors)
    views = validate_view_localization(executor, args)
    available=state.get('online_observations',[]);visible=visible_images(episode)
    consensus_by_root = state.get('initial_detector_consensus', {}) if executor.config.get('_paper_detector_consensus') else {}
    if paper:
        delivered_evidence = set(visible)
        for observation in available:
            if observation['overlay_id'] in visible and observation['root_image_id'] in visible:
                delivered_evidence.update((observation['heatmap_id'], observation['valid_id']))
        for index, item in enumerate(args['evidence_ids']):
            resource = episode.get(item)
            if resource['kind'] in ('image', 'heatmap', 'valid') and resource['id'] not in delivered_evidence:
                add('submission.visible_evidence', 'Cited image or map was not delivered to the agent',
                    path=['evidence_ids', index], actions=[submit_action], evidence=[resource['id']])
    reviews=args.get('detector_reviews',[])
    if not isinstance(reviews,list) or any(not isinstance(r,dict) for r in reviews) or len({r.get('heatmap_id') for r in reviews})!=len(reviews):
        add('submission.unique_reviews','Provide unique detector review receipts',path=['detector_reviews'],actions=[submit_action]);reject(executor,args,errors)
    by_id={r.get('heatmap_id'):r for r in reviews}
    required=[o for o in available if o['input_scope']=='full_image']
    fallback_roots=[]
    view_receipts=[]
    for root in executor.roots:
        obs=[o for o in required if o['root_image_id']==root and
             (not paper or o['overlay_id'] in visible or o['heatmap_id'] in by_id)]
        if paper and root not in visible:
            add('submission.visible_root', 'The original RGB view must be delivered before diagnosis',
                root, actions=[submit_action], evidence=[root])
        receipt=state.get('dino_availability',{}).get(root,{})
        models={family:receipt[key] for family,key in
            (('anomalyvfm','vfm_model_id'),('anomalydino','dino_model_id')) if receipt.get(key)}
        sample=executor.root_samples[root]
        eligible={}
        for family in ('anomalyvfm','anomalydino'):
            choices=[key for key,asset in executor.config.get('assets',{}).items()
                if asset['family']==family and (not asset.get('allowed_sources') or sample.get('source') in asset['allowed_sources'])
                and (family!='anomalyvfm' or asset.get('provenance',{}).get('excluded_source')==sample.get('source'))]
            if family not in models and len(choices)==1:models[family]=choices[0]
            eligible[family]=choices
        def detect_action(family,crop=False):
            arguments=dict(image_id=root)
            if family in models:arguments['model_id']=models[family]
            return dict(tool='detect_crop' if crop else 'detect',arguments=arguments,
                required_parameters=([] if 'model_id' in arguments else ['model_id'])+(['bbox'] if crop else []),
                eligible_model_ids=[models[family]] if family in models else eligible[family],
                instruction=('Choose bbox from this original RGB view; run a NEW crop forward and review its returned overlay.' if crop else
                    'Obtain the missing full-image evidence for this original view.')+
                    (' Select an eligible exact model_id from the task detector catalog; do not invent a model ID.' if 'model_id' not in arguments else ''))
        full_ready=True
        if not paper:
            if not any(o['family']=='anomalyvfm' for o in obs):
                add('submission.required_vfm','Source-excluded VFM evidence is mandatory',root,actions=[detect_action('anomalyvfm')]);full_ready=False
            from harnessad.models.visual_categories import enabled as visual_enabled
            if visual_enabled(executor.config):
                receipt=state.get('dino_availability',{}).get(root)
                if not receipt or receipt['category_id'] != category['id'] or receipt['snapshot'] != session.reference_snapshot:
                    raise FrozenCodeChanged('Category availability receipt changed')
                refs=receipt['available']
            else:refs=session.references(executor.root_samples[root])
            if refs and not any(o['family']=='anomalydino' for o in obs):
                add('submission.required_dino','Independent category DINO evidence is mandatory',root,actions=[detect_action('anomalydino')]);full_ready=False
        accepted=[];review_ready=True
        crops=[o for o in available if o['root_image_id']==root and o['input_scope']=='crop'
               and (o['overlay_id'] in visible or o['heatmap_id'] in by_id)]
        for observation in obs+crops:
            review=by_id.get(observation['heatmap_id'])
            if not review or set(review)!={'heatmap_id','accepted','reason','rejection_reason'} or type(review['accepted']) is not bool or not isinstance(review['reason'],str) or not review['reason'].strip():
                add('submission.review_required','Review every obtained heatmap explicitly',root,['detector_reviews'],[submit_action],[observation['heatmap_id']]);review_ready=False;continue
            if observation['overlay_id'] not in visible or root not in visible:
                add('submission.visible_evidence','Only actually delivered RGB/heatmaps can be reviewed',root,actions=[dict(instruction='Read the registered original RGB and this overlay before making a review.')],evidence=[observation['heatmap_id'],observation['overlay_id']]);review_ready=False;continue
            if review['accepted']:
                if review['rejection_reason'] is not None:
                    add('submission.accepted_rejection_code','Accepted evidence cannot have a rejection code',root,['detector_reviews'],[submit_action],[observation['heatmap_id']]);review_ready=False;continue
                accepted.append(observation)
            elif review['rejection_reason'] not in REJECTIONS:
                add('submission.visual_rejection','Reject only an observable visual mismatch',root,['detector_reviews'],[submit_action],[observation['heatmap_id']]);review_ready=False
        if not review_ready or not full_ready:continue
        if not paper and not accepted and not crops:
            add('submission.crop_before_fallback','Before RGB fallback, re-run a real crop heatmap',root,actions=[detect_action('anomalyvfm',True)],evidence=[o['heatmap_id'] for o in obs])
        full_decisions={o['decision']['classification'] for o in accepted if o['input_scope']=='full_image'}-{'uncalibrated'}
        if root not in consensus_by_root and len(full_decisions)>1 and not crops:add('submission.crop_for_conflict','Conflicting detector decisions require crop localization/reinspection',root,actions=[detect_action('anomalyvfm',True)],evidence=[o['heatmap_id'] for o in obs])
        decisions={o['decision']['classification'] for o in accepted}-{'uncalibrated'}
        view=next(v for v in views if v['root_image_id']==root)
        consensus = consensus_by_root.get(root)
        if consensus is not None:
            votes = [vote for vote in consensus['detectors'].values() if vote['status'] == 'ok']
            undelivered = [vote['overlay_id'] for vote in votes if vote['overlay_id'] not in visible]
            if undelivered:
                add('submission.initial_detectors_delivered', 'Review the initial original-view maps before diagnosing this view',
                    root, actions=[submit_action], evidence=undelivered)
            host_judgment = consensus['host_judgment']
            baseline_conflict = {'normal', 'anomalous'} <= {vote['classification'] for vote in votes}
            followups = {image: tool for image, tool in state['detector_followups'].get(root, {}).items()
                         if image in visible}
            if host_judgment and view['judgment'] != host_judgment:
                add('submission.host_detector_agreement',
                    f'The initial AnomalyDINO and AnomalyVFM votes fix this view as {host_judgment}',
                    root, ['views'], [submit_action], [vote['heatmap_id'] for vote in votes])
            if not host_judgment and not followups:
                add('submission.crop_for_conflict' if baseline_conflict else 'submission.detector_followup_required',
                    'Inspect a localized raw RGB crop of this original view before submitting your own judgment.',
                    root, actions=[dict(tool='crop', arguments=dict(image_id=root), required_parameters=['box'],
                        instruction='Use a relevant original-image box. Review the returned raw RGB close-up.'),
                        detect_action('anomalyvfm', True)],
                    evidence=[vote['heatmap_id'] for vote in votes])
        elif len(decisions)==1 and view['judgment'] not in decisions:
            add('submission.calibrated_consensus','A unanimous accepted calibrated decision cannot be overridden without contrary detector evidence or visual rejection',root,actions=[dict(tool='submit_inspection',instruction='Reconcile this view with the accepted calibrated evidence. A visual rejection must cite an actually observed mismatch; contrary detector evidence must be real.')],evidence=[o['heatmap_id'] for o in accepted])
        rgb_only = not paper and not accepted
        if rgb_only:
            fallback_roots.append(root)
        if rgb_only and args.get('rgb_fallback') is not True:
            add('submission.fallback_explicit', 'Explicitly mark RGB fallback when no detector map is accepted',
                root, ['rgb_fallback'], [submit_action])
        view_receipt = dict(root_image_id=root, judgment=view['judgment'],
            full_image_conflict=len(full_decisions)>1, crop_heatmap_ids=[o['heatmap_id'] for o in crops],
            accepted_classifications=sorted(decisions), rgb_fallback=rgb_only)
        if consensus is not None:
            view_receipt['full_image_conflict'] = baseline_conflict
            view_receipt['initial_detector_consensus'] = dict(consensus, followup_image_ids=sorted(followups),
                                                              followup_tools=followups)
        view_receipts.append(view_receipt)
    heatmap_ids={o['heatmap_id'] for o in available}
    for review in reviews:
        if review['heatmap_id'] not in heatmap_ids:add('submission.known_heatmap','Unknown heatmap review',path=['detector_reviews'],actions=[submit_action],evidence=[o['heatmap_id'] for o in available])
    if bool(args.get('rgb_fallback'))!=bool(fallback_roots) and not errors:add('submission.fallback_matches','RGB fallback flag must match the views without accepted detector maps',path=['rgb_fallback'],actions=[submit_action])
    reject(executor,args,errors)
    maps = []
    for observation in available:
        source = observation.get('score_fact')
        if source is None:
            raise FrozenCodeChanged('Decision lacks its observed detector score fact')
        maps.append(dict(source, delivered_to_model=(observation['root_image_id'] in visible and observation['overlay_id'] in visible),
                         review=deepcopy(by_id.get(observation['heatmap_id']))))
    current = policy(executor.config)
    return dict(protocol='decision_evidence_v1', policy_identity=digest(current),
        evidence_policy_identity=digest(current['evidence_policy']), category_id=category['id'],
        memory_snapshot=session.snapshot, rgb_fallback=bool(args.get('rgb_fallback')),
        fallback_views=fallback_roots,reviews=reviews,views=view_receipts,maps=maps)
