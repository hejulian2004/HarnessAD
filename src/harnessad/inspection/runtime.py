from contextvars import copy_context
import json
from copy import deepcopy
import os
from pathlib import Path
import time
from jsonschema.exceptions import ValidationError
from harnessad.transport.api import FlashClient, BudgetExceeded
from harnessad.transport.api_archive import agent_scope
from harnessad.transport.durable import ManagedProviderOutcomeUnknown
from harnessad.core.managed_runtime import UnknownRequestOutcome
from harnessad.core.common import digest, read_json, resolve, sha, source_identity, write_json, FrozenCodeChanged
from harnessad.core.data import validate_image
from harnessad.core.prompt_templates import load_prompt
from harnessad.inspection.routing import detector_catalog, paper_detector_catalog
from harnessad.core.store import Episode
from harnessad.core.managed_runtime import managed
from harnessad.core.task_response_buffer import flush_response_task, response_task
from harnessad.inspection.tools import ToolExecutor, schemas, effective_tool_names, FINAL_DECISION_CONTRACT, FINAL_DECISION_PROTOCOL, original_samples, validate_final_judgment
from harnessad.inspection.detection_budget import DetectionBudget, DetectionLimitExceeded, enabled as budget_enabled
from harnessad.inspection.errors import (DetectorInfrastructureError, HOST_PROGRAMMING_ERRORS,
    infrastructure_failure,check_execution_health)

USER_QUESTION = (
    'Question: Are there any defects in this image? '
    'If anomalies are found, report the evidence, location, anomaly score and final answer.'
)

def policy_identity(directory):
    directory = Path(directory)
    return digest({p.name:sha(p) for p in sorted(directory.iterdir()) if p.is_file()})

def _initial_detector_observation(executor, image_id, model_id):
    config = executor.config
    previous_tool = config.get('_managed_tool_number')
    if managed():
        config['_managed_tool_number'] = 'initial-detectors'
    try:
        return executor.execute('detect', dict(image_id=image_id, model_id=model_id,
            reason='Initial original-view detector evidence'))
    finally:
        if managed():
            if previous_tool is None:
                config.pop('_managed_tool_number', None)
            else:
                config['_managed_tool_number'] = previous_tool

def _initial_detector_consensus(executor, catalog):
    from harnessad.core.data import same_source
    from harnessad.core.managed_runtime import PauseRequested
    from harnessad.inspection.heatmap_regions import high_response_boxes
    from harnessad.inspection.heatmap_selection import _valid_registered_map

    episode, state, config = executor.episode, executor.runtime_state, executor.config
    if catalog is None:
        catalog = paper_detector_catalog(config, executor.root_samples, store=executor.online_session.store)
    all_votes = {}
    overlays = []
    disputed_views = []
    for root, sample in executor.root_samples.items():
        votes = {}
        observations = {}
        for family in ('anomalyvfm', 'anomalydino'):
            candidates = [card for card in catalog if card['family'] == family
                          and card['view_availability'][root] != 'not_applicable']
            if family == 'anomalyvfm':
                source_excluded = [card for card in candidates if same_source(sample['source'],
                    config['assets'][card['model_id']].get('provenance', {}).get('excluded_source'))]
                candidates = source_excluded or candidates
            if not candidates:
                votes[family] = dict(status='not_applicable')
                continue
            if len(candidates) != 1:
                raise ValueError(f'Initial Detection requires one applicable {family} asset for {root}')
            card = candidates[0]
            model_id = card['model_id']
            if family == 'anomalydino' and card['view_availability'][root] == 'no_independent_references':
                votes[family] = dict(model_id=model_id, status='no_independent_references')
                continue
            check_execution_health()
            try:
                observation = _initial_detector_observation(executor, root, model_id)
            except (FrozenCodeChanged, BudgetExceeded, UnknownRequestOutcome, DetectorInfrastructureError,
                    DetectionLimitExceeded, PauseRequested):
                raise
            except HOST_PROGRAMMING_ERRORS as exc:
                raise infrastructure_failure('detect', exc) from exc
            except Exception as exc:
                votes[family] = dict(model_id=model_id, status='error', error=type(exc).__name__,
                                     message=str(exc)[:500])
                continue
            if not _valid_registered_map(episode, observation):
                votes[family] = dict(model_id=model_id, status='invalid_full_image_heatmap')
                continue
            decision = observation['decision']
            votes[family] = dict(model_id=model_id, status='ok', heatmap_id=observation['heatmap_id'],
                overlay_id=observation['overlay_id'], image_score=observation['image_score'],
                threshold=decision['threshold'], classification=decision['classification'])
            observations[family] = observation
            overlays.append(observation['overlay_id'])
        vfm = votes['anomalyvfm'].get('classification')
        dino = votes['anomalydino'].get('classification')
        host_judgment = vfm if vfm == dino and vfm in ('normal', 'anomalous') else None
        if {vfm, dino} == {'normal', 'anomalous'}:
            disputed_views.append(root)
            for family, observation in observations.items():
                votes[family]['high_response_boxes'] = high_response_boxes(episode, observation)
        all_votes[root] = dict(detectors=votes, host_judgment=host_judgment)
    state['initial_detector_consensus'] = all_votes
    state['detector_followups'] = {}
    evidence = episode.image_message(overlays, 'Initial original-view detector evidence: ' + json.dumps(all_votes))
    state['messages'][1]['content'].extend(evidence['content'])
    if disputed_views:
        state['messages'][0]['content'] += (
            '\n\n' + load_prompt('detection/paper_detector_disagreement.txt')
            + '\nAffected original view IDs ' + json.dumps(disputed_views) + '.'
        )
    episode.checkpoint(state, event=('initial_detector_consensus', all_votes))

def _record_detector_followup(episode, state, action, result):
    if action['name'] not in ('crop', 'detect_crop') or result['status'] != 'ok':
        return
    images = result.get('images', ())
    if not images:
        return
    from harnessad.inspection.geometry import root_box

    crop = episode.get(images[0], 'image')
    if crop['display'] != 'rgb':
        return
    root = episode.root_id(crop)
    height, width = crop['shape'][:2]
    root_height, root_width = episode.get(root, 'image')['shape'][:2]
    if root_box([0, 0, width, height], crop['to_root']) == [0, 0, root_width, root_height]:
        return
    state['detector_followups'].setdefault(root, {})[crop['id']] = action['name']

@agent_scope('detection/inspection')
@response_task()
def inspect(config, sample, folder, manifest_identity='standalone', client=None, collection=False, *,
            recovery_attempt=None, defer_persistence=False, close_unknown_provider=False):
    from harnessad.core.data import public_sample
    from harnessad.core.config import reject_removed_features
    reject_removed_features(config)
    paper = 'paper_memory' in config
    if paper:
        from harnessad.models.visual_memory import validate_scope
        validate_scope(config, sample)
        config = dict(config, _select_heatmap=True)
    sample = public_sample(sample)
    if paper and not managed():
        from harnessad.core.data import pixel_hash
        for source in [sample, *sample.get('views', [])]:
            rgb = validate_image(source)
            if sha(resolve(source['image'])) != source['sha256'] or pixel_hash(rgb) != source['pixel_sha256']:
                raise FrozenCodeChanged('Frozen Detection input image or pixels changed')
    elif not managed():
        validate_image(sample)
    from harnessad.models.online_memory import enabled as online_enabled,settings as online_settings,ReferenceStore,backbone_identity
    online=online_enabled(config)
    from harnessad.models.visual_categories import enabled as visual_enabled
    from harnessad.inspection.resource_aliases import enabled as alias_enabled,ResourceAliases
    use_aliases=alias_enabled(config)
    if online:
        online_settings(config)
        if paper and config['online_reference_bank'].get('governance'):
            raise ValueError('Paper memory uses prediction-only admission without reference governance')
    policy = resolve(config['policy_dir'])
    skills = read_json(policy/'skills.json')
    from harnessad.core.policy import validate_skills
    validate_skills(skills)
    allowed = effective_tool_names(config,skills,collection=collection)
    select_heatmap = config.get('_select_heatmap', False)
    contracts = schemas(skills, allowed, select_heatmap=select_heatmap, paper=paper)
    if online and visual_enabled(config):
        from harnessad.inspection.evidence_plan import bind_contracts
        contracts=bind_contracts(contracts,config,sample)
    bounded_detection = budget_enabled(config)
    identity = dict(version=1, final_decision_protocol=FINAL_DECISION_PROTOCOL, sample_id=sample['id'],
                    input_sha256=sample.get('sha256'), manifest_identity=manifest_identity,
                    collection=collection)
    if managed():
        identity.update(task_number=config['_managed_task_number'], code='managed-experiment',
                        policy=config.get('_paper_policy_identity'))
    else:
        identity.update(host_lineage=digest(sample['host_lineage']), code=source_identity(),
                        config=digest(config), policy=policy_identity(policy),
                        api_endpoint=os.environ.get(config['api']['base_url_env'], 'not_configured'))
    from harnessad.workflows.bugfix_resume import transition
    repair=transition() or {}
    continuation=repair.get('detection_continuation',{})
    if sample['id'] in continuation.get('task_ids',[]):
        identity['code']=continuation['implementation']
    existing_identity=Path(folder)/'identity.json'
    saved_identity=read_json(existing_identity) if repair and existing_identity.exists() else None
    if saved_identity is not None:
        identity['code']=saved_identity['code']
    views = sample.get('views',[])
    if not paper:
        for view in views:
            validate_image(view)
    identity['views'] = [dict(id=v['id'],sha256=v.get('sha256')) for v in views]
    if online:
        dino=next(a for a in config['assets'].values() if a['family']=='anomalydino')
        store=ReferenceStore(config['online_reference_bank']['store'],backbone_identity(dino))
        from harnessad.inspection.reference_phase import prepare as prepare_reference_phase
        if recovery_attempt is None:
            governance = prepare_reference_phase(config, sample, store, identity['code'], collection=collection,
                task_snapshot=saved_identity.get('online_snapshot') if saved_identity is not None else None)
        else:
            reference_code = recovery_attempt.reference_policy_code(config)
            identity['reference_policy_implementation'] = reference_code
            governance = recovery_attempt.prepare_reference_phase(
                config, sample, store, reference_code, collection=collection)
        if visual_enabled(config):
            from harnessad.models.visual_categories import enable
            enable(store,'enable:visual_v2')
        old=Path(folder)/'identity.json'
        snapshot = (recovery_attempt.snapshot(store) if recovery_attempt is not None else
                    read_json(old).get('online_snapshot') if old.exists() else store.snapshot())
        if not snapshot:raise FrozenCodeChanged('Cannot resume a static trajectory as an online task')
        if not managed():
            store.verify_snapshot(snapshot)
        identity['online_snapshot'] = snapshot
        if governance:
            identity['reference_phase']=dict(phase=governance['phase'],policy_identity=governance['policy_identity'])
        diagnostic=config.get('_diagnostic_execution') or {}
        if diagnostic.get('reference_mode')=='frozen_initial':
            store.verify_snapshot(diagnostic['initial_snapshot'])
            identity['diagnostic_reference_snapshot']=diagnostic['initial_snapshot']
        config=deepcopy(config)
    recovery_origin = None
    if recovery_attempt is not None:
        recovery_attempt.import_episode(folder, identity)
        if recovery_attempt.balanced_source is not None:
            recovery_attempt.verify_origin(folder, identity)
            recovery_origin = recovery_attempt.origin_ref
    episode = Episode(folder, identity, buffer_task=True, run_root=config.get('_managed_output'))
    publish_task = False
    exported = False
    handed_off = False
    result_path = Path(folder) / 'result.json'

    def publish(result):
        nonlocal exported
        flush_response_task()
        episode.export(summarize=True, recovery_origin=recovery_origin)
        exported = True
        write_json(result_path, result)
        return result

    def result_from_state(state, budget):
        result = dict(sample_id=sample['id'], status=state['status'], final=state.get('final'),
                      usage=state['usage'], turns=state['turn'], tool_calls=state['tool_calls'],
                      elapsed_seconds=state['elapsed_seconds'], episode=str(Path(folder).resolve()), identity=identity)
        if budget:
            result['detection_budget'] = budget.feedback()
        if (budget or paper) and state['status'] != 'complete':
            result['failure'] = {key: state[key] for key in
                ('error', 'error_code', 'error_message', 'request_id', 'provider_outcome') if key in state}
        return result

    start = time.monotonic()
    aliases=ResourceAliases(episode) if use_aliases else None
    budget = None
    try:
        state = episode.state()
        catalog = None
        if state is None:
            root = episode.ingest(resolve(sample['image']))
            roots = [root['id']]
            roots.extend(episode.ingest(resolve(v['image']))['id'] for v in views)
            system = load_prompt('detection/system_context.txt').format(
                base_system=(policy/'system.md').read_text(), skills=json.dumps(skills))
            if not config.get('_paper_detector_consensus'):
                from harnessad.inspection.decision import instructions as decision_instructions
                system += '\n\n' + decision_instructions(config)
            if paper:
                from harnessad.learning.paper_policy import COMPONENTS
                guidance = config.get('_paper_component_guidance', {})
                if config.get('_paper_policy_identity') and set(guidance) != set(COMPONENTS):
                    raise FrozenCodeChanged('The active Detection policy must provide all nine components')
                for component in COMPONENTS:
                    if component in guidance:
                        system += '\n\n' + component.title() + ' guidance:\n' + guidance[component]
            if (config.get('_diagnostic_execution') or {}).get('crop_mode')=='mandatory_only':
                system += '\n' + load_prompt('detection/mandatory_crop_strategy.txt')
            state = dict(status='running',turn=0,tool_calls=0,roots=roots,regions=[],
                         messages=[dict(role='system',content=system)],pending=None,
                         usage=dict(prompt_tokens=0,completion_tokens=0),elapsed_seconds=0.)
            if online:
                state['online_snapshot']=snapshot
                if governance:
                    state['reference_phase']=identity['reference_phase']
                if paper and not visual_enabled(config):
                    from harnessad.models.visual_memory import category_for
                    category = category_for(store, snapshot, sample)
                    known = store.categories(snapshot, query=category['name'])['categories']
                    state['online_category'] = category
                    state['category_selection'] = dict(
                        mode='reuse' if any(row['id'] == category['id'] for row in known) else 'create',
                        representatives=[])
                    config['_online_task'] = dict(
                        snapshot=identity.get('diagnostic_reference_snapshot', snapshot),
                        task_snapshot=snapshot, category=category, store=str(store.root))
                    state['messages'][0]['content'] += (
                        '\nProduct category ID: ' + category['id'] +
                        '. Detector calls use this category. DINO admits normal whole images and safe crops '
                        'only when the reported per-view confidence reaches the active version threshold.')
                else:
                    state['messages'][0]['content'] += '\n' + load_prompt('reference/online_references.txt')
                    if visual_enabled(config):
                        state['messages'][0]['content'] += '\n' + load_prompt('reference/visual_categories.txt')
                    if paper:
                        state['messages'][0]['content'] += (
                            '\nDINO admits normal whole images and safe crops only when the reported '
                            'per-view confidence reaches the active version threshold.')
                    else:
                        from harnessad.models.reference_policy import instructions as reference_instructions
                        state['messages'][0]['content'] += '\n' + reference_instructions(config)
            if paper and not visual_enabled(config):
                catalog = paper_detector_catalog(config, original_samples(roots, sample), store=store if online else None)
            else:
                catalog = detector_catalog(config, sample, include_unselected=online and visual_enabled(config))
            episode.event('detector_catalog', dict(models=catalog))
            state['messages'].append(episode.image_message(roots, USER_QUESTION + '\n' +
                       ('Use the registered product category for prediction-only reference memory. ' if online and paper and not visual_enabled(config) else
                        ('Describe visible object shape and structure before querying or selecting a visual category. Author category hints are withheld. ' if visual_enabled(config) else 'Visually choose the object category using select_memory_category FIRST. Author category hints are withheld. ') if online else 'Category hint (verify from RGB): '+sample.get('canonical_category',sample['category'])+'. ')+
                       'Detector catalog: ' + json.dumps(catalog)))
            if bounded_detection:
                initial_budget = DetectionBudget(config,sample,episode,state)
                state['messages'][0]['content'] += '\n\n'+initial_budget.instructions()
            state['messages'][0]['content'] += '\n\n'+FINAL_DECISION_CONTRACT
            if paper:
                state['messages'][0]['content'] += (
                    '\n\nReport confidence in your overall binary judgment on a scale of 0 to 1. '
                    'For per-view judgments, also report separate confidence in each view.\n' +
                    load_prompt('detection/paper_heatmap_selection.txt'))
                if config.get('_paper_detector_consensus'):
                    state['messages'][0]['content'] += '\n\n' + load_prompt('detection/paper_detector_consensus.txt')
            elif select_heatmap:
                state['messages'][0]['content'] += '\n\n' + load_prompt('detection/heatmap_selection.txt')
            episode.checkpoint(state)
        executor = ToolExecutor(episode,config,state['roots'],sample,programs=skills.get('tool_programs'))
        executor.runtime_state=state
        if executor.online_session:
            executor.online_session.state=state
            if state.get('online_category'):
                config['_online_task']=executor.online_session.context()
        budget = DetectionBudget(config,sample,episode,state) if bounded_detection else None
        if budget:
            executor.detection_budget = budget
        if online and state.get('final') and state.get('memory_update',{}).get('status')=='failed':state['status']='complete'
        if state['status'] == 'complete':
            publish_task = True
            validate_final_judgment(state.get('final'))
            if result_path.exists():
                cached_result = read_json(result_path)
                validate_final_judgment(cached_result.get('final'))
                if not managed() and (cached_result.get('identity') != identity or cached_result.get('final') != state['final']):
                    raise FrozenCodeChanged('Cached online diagnosis disagrees with its committed state')
                if online and cached_result['status'] != 'complete':
                    finish_memory(executor, state, cached_result, folder)
                    return publish(cached_result)
                publish_task = False
                return cached_result
            recovered = dict(sample_id=sample['id'],status='complete',final=state['final'],usage=state['usage'],
                             turns=state['turn'],tool_calls=state['tool_calls'],elapsed_seconds=state['elapsed_seconds'],
                             episode=str(Path(folder).resolve()),identity=identity)
            if budget:
                recovered['detection_budget'] = budget.feedback()
            if online:
                finish_memory(executor, state, recovered, folder)
            return publish(recovered)
        error_code = state.get('error_code')
        terminal_failure = paper and error_code in ('model_output_truncated', 'provider_outcome_unknown')
        if terminal_failure and result_path.is_file():
            cached_result = read_json(result_path)
            if (cached_result.get('status') != 'incomplete' or cached_result.get('final') is not None
                    or not managed() and cached_result.get('identity') != identity
                    or cached_result.get('failure', {}).get('error_code') != error_code):
                raise FrozenCodeChanged('Sealed incomplete Detection result changed')
            return cached_result

        if not terminal_failure and config.get('_paper_detector_consensus') and not visual_enabled(config) and 'initial_detector_consensus' not in state:
            _initial_detector_consensus(executor, catalog)
        model = client or FlashClient(config)
        def model_limit():
            return budget.data['limits']['max_turns'] if budget else config['max_turns']
        while not terminal_failure and (model_limit() is None or state['turn'] < model_limit() or state['pending'] or
                (getattr(model,'durable_requests',False) and state.get('model_pending'))):
            check_execution_health()
            if not state['pending']:
                recovering=state.get('model_pending') if getattr(model,'durable_requests',False) else None
                if recovering:
                    request_id = recovering['request_id']
                elif managed():
                    request_id = f"task-{identity['task_number']:08d}-turn-{state['turn']:04d}"
                else:
                    request_id = digest([identity, state['turn']])
                remaining = config['max_turns']-state['turn'] if config['max_turns'] is not None else None
                tools_remaining = max(0,config['max_tool_calls']-state['tool_calls']) if config['max_tool_calls'] is not None else None
                if budget:
                    notice = budget.notice()
                    if online and visual_enabled(config):
                        from harnessad.inspection.evidence_plan import notice as evidence_notice
                        notice+=evidence_notice(executor,budget)
                elif remaining is None:
                    notice=(f'Execution accounting: {state["turn"]} model calls and {state["tool_calls"]} tool actions used. '
                        'Model-call count is unlimited. '+
                        ('Tool-action count is unlimited. ' if tools_remaining is None else f'{tools_remaining} tool actions remaining. ')+
                        'Inspect until evidence is sufficient, then submit a normal or anomalous inspection and state any evidence limitations in explanation. '
                        'This accounting notice is not visual evidence.')
                else:
                    notice=(f'Execution budget: {remaining} model calls remaining including this one; '
                        +(f'{tools_remaining} tool actions remaining. ' if tools_remaining is not None else 'Tool-action count is unlimited. ')+
                        'Use the evidence already available. Submit a normal or anomalous inspection '
                        'before the budget expires; on the last call use submit_inspection alone. '
                        'This budget notice is not visual evidence.')
                if not recovering:
                    if not state.get('model_preparing'):
                        state['messages'].append(dict(role='user',content=notice))
                        state['model_preparing']=dict(request_id=request_id)
                        episode.checkpoint(state)
                    elif state['model_preparing']['request_id']!=request_id:
                        raise FrozenCodeChanged('Pending detection request changed')
                    from harnessad.transport.context import prepare_call
                    prepared=prepare_call(model,aliases.to_wire(state['messages']) if aliases else state['messages'],contracts,request_id)
                    if aliases:episode.event('resource_alias_snapshot',aliases.snapshot())
                    episode.event('model_request',dict(request_id=prepared.request_id,model=config['api']['model'],
                                  messages=prepared.messages,tools=prepared.tools,
                                  context_manifest=prepared.metadata,**(dict(resource_aliases=aliases.snapshot()) if aliases else {})))
                    state['model_pending']=dict(request_id=prepared.request_id,messages=prepared.messages,tools=prepared.tools)
                    state.pop('model_preparing',None)
                    if budget:
                        state['turn'] += 1
                    episode.checkpoint(state)
                recovering=state['model_pending']
                response = model.complete(recovering['messages'],recovering['tools'],recovering['request_id'])
                wire_response=response
                if aliases:response=aliases.from_wire(response)
                episode.event('model_response',dict(request_id=recovering['request_id'],response=response,**(dict(wire_response=wire_response) if aliases else {})))
                state.pop('model_pending',None)
                choice = response['choices'][0]
                message = {k:v for k,v in choice['message'].items() if k in ('role','content','tool_calls','reasoning_content','responses_output')}
                message['role'] = 'assistant'
                if choice.get('finish_reason') == 'length' and not paper:
                    raise ValueError('Model output truncated; diagnosis is incomplete')
                state['messages'].append(message)
                if not budget:
                    state['turn'] += 1
                for key in state['usage']:
                    state['usage'][key] += response.get('usage',{}).get(key,0)
                if choice.get('finish_reason') == 'length':
                    state.update(status='incomplete', error='ModelOutputTruncated',
                                 error_code='model_output_truncated',
                                 error_message='The provider ended its response before a valid final diagnosis')
                    episode.checkpoint(state, event=('detection_terminated', dict(
                        reason=state['error_code'], request_id=recovering['request_id'], finish_reason='length')))
                    break
                calls = message.get('tool_calls',[])
                if not calls:
                    if not message.get('content'):
                        episode.event('empty_model_response',dict(request_id=request_id,
                                      finish_reason=choice.get('finish_reason')))
                    try:
                        args = json.loads(message.get('content') or '')
                        final = executor.execute('submit_inspection',args)['final']
                        accept_final(episode, state, final, 'direct_json', recovering['request_id'], config=config)
                        break
                    except (FrozenCodeChanged,BudgetExceeded,UnknownRequestOutcome,DetectorInfrastructureError):raise
                    except (ValueError,TypeError,KeyError,ValidationError) as exc:
                        from harnessad.inspection.submission_contract import error_result
                        rejected=error_result(exc)
                        rejected['instruction']='Correct all indicated contracts using actual evidence. Return submit_inspection or a valid binary diagnosis JSON object with judgment normal or anomalous; explain evidence limitations honestly.'
                        episode.event('direct_submission_rejected',rejected)
                        state['messages'].append(dict(role='user',content=json.dumps(rejected)))
                        episode.checkpoint(state)
                        continue
                state['pending'] = dict(calls=calls,index=0,images=[],final=None)
                episode.checkpoint(state)
            pending = state['pending']
            while pending['index'] < len(pending['calls']):
                check_execution_health()
                call = pending['calls'][pending['index']]
                action = call['function']
                cache_id = digest(['detection_budget',state['turn'],pending['index'],call['id']]) if budget else call['id']
                cached = episode.cached_call(cache_id,action)
                if cached is None:
                    cost = 0 if action['name']=='submit_inspection' else 2 if action['name']=='detect_crop' else len(executor.programs[action['name']]['steps']) if action['name'] in executor.programs else 1
                    used_before = budget.data['used_tools'] if budget else None
                    rejected_arguments = True
                    try:
                        name = action['name']
                        try:arguments=json.loads(action['arguments'])
                        except TypeError as exc:raise ValueError('Tool arguments must be JSON text') from exc
                        if not isinstance(arguments,dict):raise ValueError('Tool arguments must be a JSON object')
                        if name not in allowed:
                            raise ValueError('Tool is unavailable in this policy/mode')
                        if budget and state['turn'] >= model_limit() and (name!='submit_inspection' or len(pending['calls'])!=1):
                            raise DetectionLimitExceeded('model_call_budget_final_turn',
                                'No model round remains to review new observations; call submit_inspection alone')
                        if not budget and name=='detect' and 'image_id' not in arguments:
                            from harnessad.inspection.detector_batch import cost as batch_cost
                            cost=batch_cost(executor,arguments)
                        if not budget and name != 'submit_inspection' and config['max_tool_calls'] is not None and state['tool_calls']+cost > config['max_tool_calls']:
                            raise ValueError('Tool budget exhausted; submit normal or anomalous and describe evidence limitations honestly')
                        rejected_arguments = False
                        if managed():
                            executor.config['_managed_tool_number'] = f"t{state['turn']:04d}-c{pending['index']:03d}"
                        result = executor.execute(name,arguments)
                        if not budget and name=='detect' and 'image_id' not in arguments:cost=result['new_detector_calls']
                        cached = dict(result)
                        if 'status' in result:cached['result_status']=result['status']
                        cached['status']='error' if result.get('status')=='error' else 'ok'
                    except (FrozenCodeChanged,BudgetExceeded,UnknownRequestOutcome,DetectorInfrastructureError):raise
                    except HOST_PROGRAMMING_ERRORS as exc:
                        raise infrastructure_failure(name,exc) from exc
                    except Exception as exc:
                        from harnessad.inspection.submission_contract import error_result
                        cached = error_result(exc)
                        if isinstance(exc,DetectionLimitExceeded):
                            cached['code'] = exc.code
                            rejected_arguments = False
                        elif isinstance(exc, ValidationError) or 'contract_feedback' in cached:
                            rejected_arguments = True
                    if budget:
                        cost = budget.data['used_tools']-used_before
                        cached['budget'] = budget.feedback()
                        cached['detection_budget'] = budget.snapshot()
                    cached['tool_cost'] = cost
                    episode.save_call(cache_id, action, cached, observation=dict(
                        call_id=call['id'], action=action, result=cached,
                        parameter_rejection=rejected_arguments))
                if budget:
                    budget.restore(cached['detection_budget'])
                else:
                    state['tool_calls'] += cached.get('tool_cost',int(action['name'] != 'submit_inspection'))
                if config.get('_paper_detector_consensus'):
                    _record_detector_followup(episode, state, action, cached)
                state['messages'].append(dict(role='tool',tool_call_id=call['id'],content=json.dumps(cached)))
                pending['images'].extend(cached.get('images',[]))
                if 'region' in cached:
                    state['regions'].append(cached['region'])
                if 'final' in cached:
                    validate_final_judgment(cached['final'])
                    if len(pending['calls']) != 1:
                        raise ValueError('Final submission must be the only call in its response')
                    pending['final'] = cached['final']
                pending['index'] += 1
                episode.checkpoint(state)
            if pending['images']:
                state['messages'].append(episode.image_message(pending['images']))
            final = pending['final']
            state['pending'] = None
            if final:
                accept_final(episode, state, final, 'submit_inspection', pending['calls'][0]['id'], config=config)
                break
            episode.checkpoint(state)
        if state['status'] != 'complete':
            state['status'] = 'incomplete'
            if model_limit() is not None and state['turn'] >= model_limit() and not state.get('error_code'):
                state.update(error='DetectionBudgetExceeded',error_code='model_call_budget_exhausted',
                    error_message='Detection model-call budget exhausted without a valid inspection submission')
                episode.checkpoint(state, event=('detection_terminated', dict(reason=state['error_code'])))
        if state['status'] == 'complete':
            validate_final_judgment(state.get('final'))
        state['elapsed_seconds'] += time.monotonic()-start
        result = result_from_state(state, budget)
        def persist():
            if online and state['status'] == 'complete':
                finish_memory(executor, state, result, folder)
            episode.checkpoint(state)
            return publish(result)

        if defer_persistence and not paper:
            from harnessad.execution.task_persistence import TaskWrite
            context = copy_context()

            def finish():
                try:
                    return persist()
                finally:
                    episode.close()

            handed_off = True
            return TaskWrite(lambda: context.run(finish))
        publish_task = True
        return persist()
    except Exception as exc:
        from harnessad.core.managed_runtime import PauseRequested
        from harnessad.transport.openai_sdk import KnownRequestNotSentError
        current_state = episode.state() or dict(turn=0, tool_calls=0)
        if close_unknown_provider and managed() and paper and isinstance(exc, ManagedProviderOutcomeUnknown):
            current_state.update(status='incomplete', final=None, error=type(exc).__name__,
                                 error_code='provider_outcome_unknown', error_message=str(exc)[:1000],
                                 request_id=exc.request_id, provider_outcome='unknown')
            current_state['elapsed_seconds'] += time.monotonic() - start
            episode.checkpoint(current_state, event=('detection_terminated', dict(
                reason='provider_outcome_unknown', request_id=exc.request_id, provider_outcome='unknown')))
            publish_task = True
            return publish(result_from_state(current_state, budget))
        recoverable = isinstance(exc, (BudgetExceeded, DetectorInfrastructureError,
                                       KnownRequestNotSentError, PauseRequested))
        if not isinstance(exc, (BudgetExceeded, FrozenCodeChanged, UnknownRequestOutcome,
                                DetectorInfrastructureError, KnownRequestNotSentError, PauseRequested)):
            publish_task = True
        elif recoverable and current_state.get('turn', 0) > 0 and (
                getattr(client, 'durable_requests', False) or not current_state.get('model_pending')):
            publish_task = True
        current_state.update(status='incomplete', error=type(exc).__name__, error_message=str(exc)[:1000])
        from harnessad.transport.context import _is_overflow
        episode.checkpoint(current_state, event=('failure', dict(error=type(exc).__name__, message=str(exc)[:1000],
            context_overflow=_is_overflow(exc))))
        raise
    finally:
        if not handed_off:
            try:
                if publish_task and not exported:
                    flush_response_task()
                    episode.export(summarize=True, recovery_origin=recovery_origin)
            finally:
                episode.close()

def accept_final(episode, state, final, via, source_id, *, config=None):
    state.update(final=final, status='complete')
    receipt = dict(via=via, source_id=source_id, judgment=final['judgment'],
                   final_identity=digest(final), final=final)
    if config is not None and 'paper_memory' in config:
        receipt.update(confidence=final['confidence'], localization_evidence_gaps=[
            root for root, selected in final['selected_heatmaps'].items() if selected is None])
    if 'rgb_fallback' in final:
        receipt['rgb_fallback'] = final['rgb_fallback']
    if config is not None and 'decision_receipt' not in final:
        from harnessad.inspection.decision import policy
        value = policy(config)
        receipt.update(decision_policy_identity=digest(value), evidence_policy_identity=digest(value['evidence_policy']))
    episode.checkpoint(state, event=('accepted_final', receipt))

def finish_memory(executor,state,result,folder):
    from harnessad.inspection.reference_build import read_receipt
    try:
        update, reference = executor.online_session.publish(state['final'])
        build = read_receipt(folder, reference)
        previous = state.get('reference_build_identity')
    except BaseException as exc:
        state['memory_update']=dict(status='failed',error=type(exc).__name__,message=str(exc)[:1000])
        result.update(memory_update=state['memory_update'],classification_status='complete',status='incomplete')
        executor.episode.checkpoint(state)
        raise
    state['status']='complete';state['memory_update']=update
    result.update(memory_update=update,reference_build_receipt=reference,status='complete')
    state['reference_build_identity'] = reference['identity']
    event = None if previous is not None else ('reference_build_completed', dict(
        receipt=reference,plan=build['plan'],revision=update['revision'],
        no_safe_patches=build['no_safe_patches'], new_features=build['new_features'],
        no_safe_patch_roots=[view['root_image_id'] for view in build['views'] if view['status']=='no_safe_patch'],
        reused_features=build['reused_features'], category_mode=build['category_selection']['mode']))
    executor.episode.checkpoint(state,event=event)
