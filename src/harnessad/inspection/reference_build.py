import json
from copy import deepcopy
from pathlib import Path

from harnessad.core.common import FrozenCodeChanged, digest, immutable_json, read_json, sha
from harnessad.core.managed_runtime import managed
from harnessad.models.online_memory import clean_rectangles
from harnessad.models.reference_policy import policy as construction_policy

PLAN_PROTOCOL = 'reference_build_plan_v1'
RECEIPT_PROTOCOL = 'reference_build_receipt_v1'
PLAN_NAME = 'reference_build_plan.json'
RECEIPT_NAME = 'reference_build_receipt.json'

def _sealed(value, protocol):
    if (not isinstance(value, dict) or value.get('protocol') != protocol
            or value.get('identity') != digest({key: item for key, item in value.items() if key != 'identity'})):
        raise FrozenCodeChanged('Reference construction evidence changed')
    return value

def validate_category_selection(selection, category, task_id, *, visual):
    fields = {'mode','representatives'}
    if visual:
        fields.update(('reason','description','creation_receipt'))
    if (not isinstance(selection, dict) or set(selection) != fields
            or selection['mode'] not in ('create','reuse') or not isinstance(selection['representatives'], list)):
        raise FrozenCodeChanged('Reference build requires a complete category selection')
    for row in selection['representatives']:
        if (not isinstance(row, dict) or set(row) != {'contribution_id','category_id','source','image_id'}
                or row['category_id'] != category['id']):
            raise FrozenCodeChanged('Reference category representative changed')
    if visual:
        if any(not isinstance(selection[key], str) or not selection[key].strip() for key in ('reason','description')):
            raise FrozenCodeChanged('Reference category selection lost its visual explanation')
        receipt = selection['creation_receipt']
        if selection['mode'] == 'create':
            if (not isinstance(receipt, dict) or receipt.get('kind') != 'visual_category_created'
                    or receipt.get('category') != category or receipt.get('task_id') != task_id
                    or receipt.get('authority') != 'visual_rgb_only'):
                raise FrozenCodeChanged('Reference category creation receipt changed')
        elif receipt is not None:
            raise FrozenCodeChanged('Reference category reuse cannot bind a creation receipt')
    return selection

def build_plan(session, final, task, binding):
    from harnessad.inspection.trace_summary import episode_event_ref
    episode = session.episode
    state = session.state
    identity = episode.folder.name if managed() else digest(read_json(episode.folder/'identity.json'))
    final_identity = f'{identity}:final' if managed() else digest(final)
    accepted = episode.db.select('events', ('seq','value'), where=lambda row: row['kind']=='accepted_final', order=('seq',)).fetchall()
    if len(accepted) != 1:
        raise FrozenCodeChanged('Reference build requires one accepted final judgment')
    seq, raw = accepted[0]
    marker = json.loads(raw)
    accepted_ref = episode_event_ref(session.sample['id'], identity, dict(seq=seq,kind='accepted_final',value=marker))
    category = state['online_category']
    selection = validate_category_selection(state.get('category_selection'), category, session.sample['id'],
        visual=session.options.get('category_protocol') == 'visual_v2')
    transaction = dict(store=str(session.store.root), task=task, binding=binding)
    context = dict(protocol=PLAN_PROTOCOL, task_id=session.sample['id'], episode_identity=identity,
        accepted_final=accepted_ref, final_identity=final_identity, category=deepcopy(category),
        category_selection=deepcopy(selection), transaction=transaction,
        task_snapshot=deepcopy(session.snapshot), reference_snapshot=deepcopy(session.reference_snapshot),
        construction_policy_identity=(session.config.get('_paper_policy_identity') if managed()
                                      else digest(construction_policy(session.config))))
    path = episode.folder / PLAN_NAME
    if path.exists():
        existing = read_json(path)
        if not managed():
            existing = _sealed(existing, PLAN_PROTOCOL)
        if not managed() and any(existing.get(key) != value for key, value in context.items()):
            raise FrozenCodeChanged('Reference build retry changed its frozen plan')
        return _checkpoint_plan(episode, state, existing)
    roots = state['roots']
    samples = [session.sample] + session.sample.get('views', [])
    views = []
    for view in final['views']:
        root = episode.get(view['root_image_id'], 'image')
        metadata = samples[roots.index(root['id'])]
        height, width = root['shape'][:2]
        memory = None
        if 'paper_memory' in session.config:
            from harnessad.models.visual_memory import plan_view
            memory, coverage = plan_view(session, final, view, root, metadata)
            boxes = memory['normal_regions']
        elif view['judgment'] == 'normal':
            boxes = [[0, 0, width, height]]
            coverage = dict(covered_pixels=width*height, uncovered_pixels=0, excluded_boxes=[])
        else:
            boxes, coverage = clean_rectangles(root['shape'], view['boxes'],
                session.options['crop_size'], session.options['minimum_crop'])
        source = metadata.get('pixel_sha256') or metadata.get('source_image_id') or metadata['image']
        contribution = digest(dict(pixels=source, category=category['id'], boxes=boxes,
            backbone=session.store.identity['backbone'])) if boxes else None
        views.append(dict(root_image_id=root['id'], view_id=metadata['id'], judgment=view['judgment'],
            registered_rgb=dict(id=root['id'], sha256=root['sha256'], shape=root['shape']),
            pixel_sha256=metadata.get('pixel_sha256'), image_sha256=metadata.get('sha256'),
            boxes=boxes, coverage=coverage, excluded_boxes=deepcopy(view['boxes']),
            contribution_id=contribution, skip_reason=None if boxes else (
                memory['evidence_gap'] if memory else 'no_complement_tile_meets_minimum_crop')))
        if memory is not None:
            views[-1]['visual_memory'] = memory
    body = dict(context, views=views)
    result = dict(body, identity=f'{identity}:reference-plan' if managed() else digest(body))
    immutable_json(path, result)
    return _checkpoint_plan(episode, state, result)

def _checkpoint_plan(episode, state, plan):
    previous = state.get('reference_build_plan_identity')
    if previous is None:
        state['reference_build_plan_identity'] = plan['identity']
        views = [{key:view[key] for key in ('root_image_id','judgment','boxes','coverage','skip_reason')}
                 for view in plan['views']]
        episode.checkpoint(state, event=('reference_build_planned', dict(
            plan=dict(path=PLAN_NAME, sha256=None if managed() else sha(episode.folder/PLAN_NAME),
                      identity=plan['identity']),
            views=views)))
    return plan

def finish_build(session, plan, committed):
    folder = session.episode.folder
    if (committed.get('status') != 'committed'
            or committed.get('task') != plan['transaction']['task'] or committed.get('category') != plan['category']):
        raise FrozenCodeChanged('Reference build lost its committed transaction')
    observed = committed['views']
    if len(observed) != len(plan['views']) or any(
            item['root_image_id'] != expected['root_image_id'] or item.get('contribution_id') != expected['contribution_id']
            for item, expected in zip(observed, plan['views'])):
        raise FrozenCodeChanged('Reference publication changed the frozen build geometry')
    body = dict(protocol=RECEIPT_PROTOCOL, task_id=plan['task_id'], episode_identity=plan['episode_identity'],
        accepted_final=plan['accepted_final'], final_identity=plan['final_identity'],
        plan=dict(path=PLAN_NAME, sha256=None if managed() else sha(folder/PLAN_NAME), identity=plan['identity']),
        category=plan['category'], category_selection=plan['category_selection'], transaction=plan['transaction'],
        task_snapshot=plan['task_snapshot'], reference_snapshot=plan['reference_snapshot'],
        committed_snapshot=session.store.snapshot(committed['revision']),
        new_contributions=committed['new_contributions'], views=observed,
        new_features=sum(item.get('features',0) for item in observed if item.get('feature_status') == 'new'),
        reused_features=sum(item.get('features',0) for item in observed if item.get('feature_status') == 'reused'),
        no_safe_patches=sum(item['status']=='no_safe_patch' for item in observed))
    value = dict(body, identity=f'{folder.name}:reference-result' if managed() else digest(body))
    path = folder/RECEIPT_NAME
    immutable_json(path, value)
    return dict(path=RECEIPT_NAME, sha256=None if managed() else sha(path), identity=value['identity'])

def read_receipt(folder, reference):
    return _read(folder, reference, RECEIPT_NAME, RECEIPT_PROTOCOL, require_identity=True)

def read_plan(folder, reference):
    return _read(folder, reference, PLAN_NAME, PLAN_PROTOCOL, require_identity=True)

def read_sealed_build(folder, reference):
    return _read(folder, reference, RECEIPT_NAME, RECEIPT_PROTOCOL, require_identity=False)

def _read(folder, reference, name, protocol, *, require_identity):
    from harnessad.core.file_integrity import IMMUTABLE_FILES, verify_file
    expected = {'path', 'sha256', 'identity'} if require_identity else {'path', 'sha256'}
    if not isinstance(reference, dict) or set(reference) != expected or reference['path'] != name:
        raise FrozenCodeChanged('Reference construction evidence reference changed')
    path = Path(folder).absolute() / name
    if path.resolve() != path:
        raise FrozenCodeChanged('Reference construction evidence path changed')
    if managed():
        return read_json(path)
    verify_file(path, reference['sha256'], cache=IMMUTABLE_FILES)
    value = _sealed(read_json(path), protocol)
    return value
