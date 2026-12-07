from pathlib import Path

from harnessad.core.common import digest, resolve, sha, source_identity

DEVELOPMENT={'train','development','discovery','discovery_learning'}
FROZEN={'test','acceptance','private_validation','private_audit','final_test'}

def enabled(config):
    value=config.get('online_reference_bank',{}).get('governance',{})
    if value is False:return False
    if not isinstance(value,dict) or set(value)-{'enabled'} or type(value.get('enabled',False)) is not bool:
        raise ValueError('Reference governance requires an explicit boolean enabled setting')
    return value.get('enabled',False)

def phase_for(config,sample):
    from harnessad.transport.api_archive import _SCOPE
    values=[config.get('_reference_stage'),sample.get('split'),_SCOPE.get().get('authority')]
    values.extend(view.get('split') for view in sample.get('views',[]))
    values=[value.strip().casefold() for value in values if isinstance(value,str)]
    if any(value in FROZEN or value.startswith(('private_','test_','acceptance_')) for value in values):
        return 'test'
    if any(value in DEVELOPMENT for value in values):return 'development'
    raise ValueError('Governed references require an explicit development or test phase')

def _policy_body(config,code_identity=None):
    from harnessad.inspection.decision import policy
    from harnessad.inspection.reference_admission import effective_policy
    from harnessad.models.reference_policy import policy as construction_policy,limits as construction_limits
    from harnessad.transport.context import settings as context_settings
    folder=resolve(config['policy_dir'])
    files={p.name:sha(p) for p in sorted(folder.iterdir()) if p.is_file()}
    options=config.get('online_reference_bank',{})
    api=config.get('api',{})
    return dict(protocol='reference_phase_policy_v1',code=code_identity or source_identity(),
        components=files,decision=policy(config),admission=effective_policy(config),assets=config.get('assets',{}),
        model={k:api.get(k) for k in ('model','temperature','max_tokens','reservation_output_tokens')},
        context_management=context_settings(config),
        data_protocol=config.get('protocol'),targets=config.get('target_categories',[]),
        max_turns=config.get('max_turns'),max_tool_calls=config.get('max_tool_calls'),
        detection_budget=config.get('detection_budget'),
        reference_construction=construction_policy(config),construction_limits=construction_limits(config),
        reference_options={k:options.get(k) for k in ('crop_size','minimum_crop','reference_block','governance')})

def fingerprint(config,code_identity=None):
    return digest(_policy_body(config,code_identity))

def host_fix_policy_fingerprints(config):
    from harnessad.workflows.bugfix_resume import transition
    body=_policy_body(config);codes={body['code']}
    repair=transition()
    if repair is not None:
        if config.get('expected_code_identity'):
            codes.add(config['expected_code_identity'])
        codes.update((repair['implementation'],repair['original_implementation'],
            *repair.get('prior_implementations',[])))
        continuation=repair.get('detection_continuation',{}).get('implementation')
        if continuation is not None:codes.add(continuation)
    return {digest(dict(body,code=code)) for code in codes}

def same_policy_after_host_fix(config,left,right):
    if left==right:return True
    versions=host_fix_policy_fingerprints(config)
    return left in versions and right in versions

def scope_fingerprint(config,scope):
    from harnessad.workflows.bugfix_resume import transition
    continuation=(transition() or {}).get('detection_continuation',{})
    tasks={row['id'] for row in scope['rows']}
    code=continuation.get('implementation') if tasks and tasks.issubset(
        continuation.get('task_ids',[])) else None
    identity=fingerprint(config,code)
    if transition() is not None and enabled(config):
        from harnessad.models.online_memory import ReferenceStore,backbone_identity
        asset=next(a for a in config['assets'].values() if a['family']=='anomalydino')
        store=ReferenceStore(config['online_reference_bank']['store'],backbone_identity(asset))
        current=store.governance(store.snapshot())
        if current and same_policy_after_host_fix(config,identity,current['policy_identity']):
            return current['policy_identity']
    return identity

def prepare(config,sample,store,code_identity=None,*,collection=False,action_id=None,task_snapshot=None):
    governed=enabled(config)
    current=store.governance(store.snapshot())
    if not governed:
        if current:
            raise ValueError('A governed reference store cannot bypass its phase lock through legacy configuration')
        return None
    phase=phase_for(config,sample)
    from harnessad.workflows.bugfix_resume import transition
    if transition() is not None:
        code_identity=config.get('expected_code_identity') or code_identity
    identity=fingerprint(config,code_identity)
    if config.get('_online_task'):
        raise ValueError('Governed inspection cannot accept an externally supplied task reference context')
    if phase=='test' and config.get('_diagnostic_execution'):
        raise ValueError('Test reference policy cannot enable development diagnostic controls')
    if phase=='test' and collection:
        raise ValueError('Test reference policy cannot enable training-region collection')
    if current and current['phase']==phase and same_policy_after_host_fix(config,
            current['policy_identity'],identity):
        if task_snapshot is not None:
            original=store.governance(task_snapshot)
            if original and original['phase']==phase and same_policy_after_host_fix(config,
                    original['policy_identity'],identity):
                return original
        return current
    return store.ensure_phase(phase,identity,action_id=action_id)
