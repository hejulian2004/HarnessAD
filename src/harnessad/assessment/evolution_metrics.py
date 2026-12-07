from collections import Counter, defaultdict
from copy import deepcopy
from functools import partial
import json
import math
from pathlib import Path
from harnessad.core.json_store import JsonStore

import numpy as np
from PIL import Image
from scipy.stats import rankdata

from harnessad.assessment.detection_evidence import accepted_final, resource_array, resource_directory
from harnessad.assessment.spatial import array, legal
from harnessad.core.common import FrozenCodeChanged, digest, immutable_json, read_json, resolve, sha
from harnessad.core.data import pixel_hash
from harnessad.inspection.trace_summary import read_score_facts, validate_trace_summary
from harnessad.workflows.planning import assert_complete, category

AUTHORITY = 'post_detection_discovery_only'
PRIVATE = {'private', 'private_validation', 'private_audit', 'acceptance', 'test',
           'final_test', 'fixed_development_selection_panel'}

def _discovery(value):
    for key in ('split', 'role', 'scope', 'authority', 'reflection_role'):
        role = value.get(key)
        if isinstance(role, str) and (role.strip().casefold() in PRIVATE or
                role.strip().casefold().startswith(('private_', 'test_', 'acceptance_'))):
            raise ValueError('Private metrics cannot enter discovery feedback')
    if value.get('private') is True or value.get('comparison_authority'):
        raise ValueError('Private metrics cannot enter discovery feedback')

def _guard(report, scope=None):
    _discovery(report); _discovery(report.get('identity', {}))
    if scope is not None:
        _discovery(scope)
        for row in scope.get('rows', []):
            _discovery(row)
            for view in row.get('views', []): _discovery(view)
    for row in report.get('records', []): _discovery(row)

def _mean(values):
    values = [float(value) for value in values if value is not None]
    return sum(values) / len(values) if values else None

def _ratio(a, b):
    return float(a / b) if b else None

def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)

def _union(boxes, hw):
    result = np.zeros(hw, bool)
    for box in boxes:
        if not legal(box, hw): raise ValueError('Invalid original-coordinate metric bbox')
        x1, y1 = np.floor(box[:2]).astype(int)
        x2, y2 = np.ceil(box[2:]).astype(int)
        result[y1:y2, x1:x2] = True
    return result

def _truth(view, root, resources, allow_label=True, *, load_array=array):
    hw = tuple(view['shape_hw'])
    image_path = view.get('image')
    if image_path:
        path = resolve(image_path)
        expected = view.get('image_sha256', view.get('sha256'))
        if not expected:
            raise FrozenCodeChanged('Metric original image changed or unsealed')
        with Image.open(path) as image: rgb = np.asarray(image.convert('RGB'))
        if rgb.shape[:2] != hw: raise FrozenCodeChanged('Metric original image shape changed')
        if root is not None:
            if root not in resources or resources[root]['kind'] != 'image':
                raise FrozenCodeChanged('Metric view does not match the registered original root')
    mask = None
    if view.get('mask'):
        path = resolve(view['mask'])
        if not view.get('mask_sha256'):
            raise FrozenCodeChanged('Metric annotation changed or unsealed')
        with Image.open(path) as image: mask = np.asarray(image.convert('L')) > 0
        if mask.shape != hw: raise FrozenCodeChanged('Metric mask must use original coordinates')
    label = view.get('label') if allow_label else None
    if label == 0 and type(label) is int and mask is not None and mask.any():
        raise ValueError('Normal view label conflicts with its defect mask')
    if type(label) is not int or label not in (0, 1):
        label = int(mask.any()) if mask is not None else None
    return hw, mask, label

def _pixel_score(values, truth):
    positive = int(truth.sum()); negative = len(truth) - positive
    if not positive or not negative:
        return dict(ap=None, auroc=None, unavailable_reason='valid_domain_requires_both_labels')
    order = np.argsort(-values, kind='stable'); labels = truth[order]
    ends = np.r_[np.nonzero(np.diff(values[order]))[0], len(values)-1]
    tp = np.cumsum(labels)[ends]; recall = tp / positive
    precision = tp / (ends+1)
    return dict(ap=float(np.sum(np.diff(np.r_[0., recall])*precision)),
        auroc=float((rankdata(values)[truth].sum()-positive*(positive+1)/2)/(positive*negative)),
        unavailable_reason=None)

def _heatmaps(resources, root, mask, hw, observations, config, *, load_array=array):
    facts = []
    by_id = {row.get('heatmap_id'): row for row in observations}
    for resource in resources.values():
        if resource.get('kind') != 'heatmap' or resource.get('root_id') != root: continue
        observation = by_id.get(resource['id'], {})
        model = resource.get('model_id')
        family = observation.get('family') or config.get('assets', {}).get(model, {}).get('family') or 'unknown'
        transform = np.asarray(resource.get('to_root'), dtype=float)
        shape = tuple(resource.get('shape', []))
        native = transform.shape == (3, 3) and np.array_equal(transform, np.eye(3)) and shape == hw
        recorded_scope = observation.get('input_scope')
        scope = recorded_scope if recorded_scope in ('full_image', 'crop') else 'full_image' if native else 'crop'
        fact = dict(heatmap_id=resource['id'], model_id=model, family=family, input_scope=scope,
            scope_origin='recorded_observation' if recorded_scope in ('full_image', 'crop') else 'geometry_fallback',
            ap=None, auroc=None, anomaly_coverage=None, valid_pixels=0, positive_pixels=None,
            unavailable_reason=None)
        support = [r for r in resources.values() if r.get('kind') == 'valid' and r.get('heatmap_id') == resource['id']]
        if mask is None: fact['unavailable_reason'] = 'missing_mask'
        elif len(shape) != 2 or len(support) != 1: fact['unavailable_reason'] = 'missing_or_ambiguous_valid_domain'
        elif support[0].get('root_id') != root or not np.array_equal(np.asarray(support[0].get('to_root')), transform):
            fact['unavailable_reason'] = 'valid_domain_frame_mismatch'
        else:
            native_truth = None
            if native: native_truth = mask
            elif transform.shape == (3, 3) and np.allclose(transform, [[1,0,transform[0,2]],[0,1,transform[1,2]],[0,0,1]], atol=1e-9):
                offset = transform[:2,2]
                if np.allclose(offset, np.round(offset), atol=1e-9):
                    x, y = np.round(offset).astype(int); h, w = shape
                    if 0 <= x < x+w <= hw[1] and 0 <= y < y+h <= hw[0]: native_truth = mask[y:y+h, x:x+w]
            if native_truth is None: fact['unavailable_reason'] = 'unsupported_frame_no_resizing'
            else:
                values = load_array(resource); valid = load_array(support[0]).astype(bool)
                if values.shape != shape or valid.shape != shape or not np.isfinite(values[valid]).all():
                    raise FrozenCodeChanged('Metric heatmap/valid domain changed')
                fact.update(valid_pixels=int(valid.sum()), positive_pixels=int(native_truth[valid].sum()),
                    anomaly_coverage=_ratio(int(native_truth[valid].sum()), int(mask.sum())))
                fact.update(_pixel_score(values[valid], native_truth[valid]))
        facts.append(fact)
    return facts

def _new_contributions(report, record, config):
    update = record.get('memory_update')
    if not update or update.get('status') != 'committed': return update, None, 'no_committed_memory_update'
    root = report.get('online_reference_execution', {}).get('store') or config.get('online_reference_bank', {}).get('store')
    database = resolve(root) / 'references.json' if root else None
    if database is None or not database.is_file(): return update, None, 'reference_store_unavailable'
    with JsonStore(database, readonly=True) as db:
        row = db.select('commits', ('task','value'), where=lambda row: row['revision']==update.get('revision')).fetchone()
        if row is None or row[0] != update.get('task') or json.loads(row[1]) != update:
            raise FrozenCodeChanged('Metric reference commit does not match the task receipt')
        values = [json.loads(raw) for raw, in db.select('contributions', ('value',), where=lambda row: row['revision']==update['revision'], order=('id',))]
    if len(values) != update.get('new_contributions'):
        raise FrozenCodeChanged('Metric newly committed contribution count changed')
    for value in values:
        pass
    return update, values, None

def _task(report, record, task, config):
    summary = validate_trace_summary(record)
    resources, roots = resource_directory(record, summary)
    if roots and len(roots) != len(task['views']): raise FrozenCodeChanged('Metric root/view count differs')
    available = summary['source'] is not None
    score_facts = summary['score_facts']
    observations = read_score_facts(record)['rows'] if score_facts and score_facts['count'] else []
    final, decision_evidence = accepted_final(record, summary)
    load_array = partial(resource_array, record)
    final_views = {v['root_image_id']: v for v in final.get('views', [])}
    reviews = {r['heatmap_id']: r for r in final.get('detector_reviews', [])}
    update, contributions, memory_reason = _new_contributions(report, record, config)
    memory_views = {v['root_image_id']: v for v in (update or {}).get('views', [])}
    views = []; heatmaps = []; overrides = []
    for index, source in enumerate(task['views']):
        _discovery(source)
        root = roots[index] if roots else None
        allow_label = len(task['views']) == 1 or index > 0 or source.get('label_scope') == 'view'
        hw, mask, truth_label = _truth(source, root, resources, allow_label=allow_label, load_array=load_array)
        if truth_label is None and len(task['views']) == 1: truth_label = record['label']
        bound = final_views.get(root, {})
        prediction = bound.get('judgment')
        if prediction is None and len(task['views']) == 1: prediction = record.get('prediction')
        boxes = bound.get('boxes', [f['box'] for f in record.get('findings', []) if root is not None and f.get('root_image_id') == root])
        bad = any(not legal(box, hw) for box in boxes)
        selected = _union(boxes, hw) if not bad else None
        if record['status'] != 'complete' or root is None: selected = None
        pixels = int(mask.sum()) if mask is not None else None
        count = int(selected.sum()) if selected is not None else None
        hit = int((selected & mask).sum()) if selected is not None and mask is not None else None
        view = dict(view=index, view_id=source.get('id', str(index)), root_image_id=root,
            label=truth_label, prediction=prediction, annotation_status='missing_mask' if mask is None else 'mask' if pixels else 'empty_mask',
            anomaly_pixels=pixels, predicted_pixels=count, covered_anomaly_pixels=hit,
            anomaly_coverage=_ratio(hit, pixels) if hit is not None else None,
            normal_region_fraction=_ratio(count-hit, count) if hit is not None else None,
            illegal_box=bad, unavailable_reason='incomplete_execution' if record['status'] != 'complete' else
                'no_registered_original_root' if root is None else
                'illegal_prediction_box' if bad else 'missing_mask' if mask is None else None)
        receipt = memory_views.get(root, {})
        submitted = _union(receipt.get('boxes', []), hw) if receipt else None
        own = [v for v in (contributions or []) if v.get('view') == source.get('id') or v.get('pixel_sha256') == source.get('pixel_sha256')]
        added = _union([box for value in own for box in value.get('regions', [])], hw) if contributions is not None else None
        for prefix, region in [('submitted', submitted), ('new', added)]:
            area = int(region.sum()) if region is not None else None
            abnormal = int((region & mask).sum()) if region is not None and mask is not None else None
            view[prefix+'_reference_pixels'] = area
            view[prefix+'_anomalous_pixels'] = abnormal
            view[prefix+'_contamination'] = _ratio(abnormal, area) if abnormal is not None else None
        maps = _heatmaps(resources, root, mask, hw, observations, config, load_array=load_array) if root is not None else []
        view['heatmaps'] = maps; heatmaps.extend(maps)
        for family in ('anomalyvfm', 'anomalydino'):
            baseline = next((o for o in observations if o.get('root_image_id') == root and o.get('family') == family and o.get('input_scope') == 'full_image'), None)
            classification = (baseline or {}).get('classification')
            threshold = (baseline or {}).get('threshold')
            reason = ('no_full_image_evidence' if baseline is None else
                'uncalibrated_threshold' if threshold is None or classification not in ('normal', 'anomalous') else
                'view_ground_truth_unavailable' if truth_label is None else
                'incomplete_view_prediction' if record['status'] != 'complete' or prediction not in ('normal', 'anomalous') else None)
            overridden = prediction != classification if reason is None else None
            correct = ('anomalous' if truth_label else 'normal') if truth_label is not None else None
            review = reviews.get((baseline or {}).get('heatmap_id'))
            overrides.append(dict(view=index, family=family, threshold=threshold,
                baseline=classification, final=prediction, evaluable=reason is None, overridden=overridden,
                corrected=bool(overridden and classification != correct and prediction == correct) if reason is None else None,
                harmed=bool(overridden and classification == correct and prediction != correct) if reason is None else None,
                accepted=(review or {}).get('accepted'), rejection_reason=(review or {}).get('rejection_reason'),
                unavailable_reason=reason))
        views.append(view)
    calls = record['detector_usage']['calls'] if available else []
    crop_calls = [o for o in calls if o.get('input_scope') == 'crop' and o['status'] in ('ok', 'error')]
    tools = summary['tools']
    detect_crop_actions = tools['by_tool'].get('detect_crop', 0) if available else None
    valid_prediction = record.get('prediction') in ('normal', 'anomalous') and record['status'] == 'complete'
    memory = dict(status=(update or {}).get('status', 'unavailable'), unavailable_reason=memory_reason,
        revision=(update or {}).get('revision'), new_contributions=len(contributions) if contributions is not None else None,
        new_features=sum(v['count'] for v in contributions) if contributions is not None else None,
        contribution_ids=[v['id'] for v in contributions] if contributions is not None else [],
        submitted_contamination=_mean(v['submitted_contamination'] for v in views),
        new_contamination=_mean(v['new_contamination'] for v in views),
        new_reference_pixels=sum(v['new_reference_pixels'] or 0 for v in views if v['new_anomalous_pixels'] is not None),
        new_anomalous_pixels=sum(v['new_anomalous_pixels'] or 0 for v in views),
        submitted_evaluable_views=sum(v['submitted_contamination'] is not None for v in views),
        dino_available=bool(any(o.get('family') == 'anomalydino' for o in observations))
            if roots and config.get('online_reference_bank',{}).get('enabled') else None,
        seconds=(update or {}).get('memory_seconds'),
        growth_gain=dict(status='not_evaluated', value=None, requires='paired_online_memory_diagnostic'))
    return dict(task_id=record['id'], category=category(record), object_id=record['object_id'],
        status=record['status'], label=record['label'], prediction=record.get('prediction'),
        visual_category_id=decision_evidence.get('category_id') or ((update or {}).get('category') or {}).get('id'),
        classification=dict(evaluable=valid_prediction, correct=record['prediction'] == ('anomalous' if record['label'] else 'normal') if valid_prediction else None),
        localization=dict(box_iou=record.get('box_iou'), anomaly_coverage=_mean(v['anomaly_coverage'] for v in views),
            normal_region_fraction=_mean(v['normal_region_fraction'] for v in views),
            evaluable_views=sum(v['anomaly_coverage'] is not None for v in views)),
        memory=memory, crop=dict(trace_available=available, calls=len(crop_calls) if available else None,
            unavailable_reason=None if available else 'missing_trace',
            successful_calls=sum(o.get('status') == 'ok' for o in crop_calls) if available else None,
            seconds=sum(o.get('seconds', 0) for o in crop_calls if _finite(o.get('seconds'))) if available else None,
            detect_crop_actions=detect_crop_actions,
            extra_primitive_operations=2*detect_crop_actions if available else None,
            anomaly_coverage=_mean(_mean(h['anomaly_coverage'] for h in v['heatmaps'] if h['input_scope'] == 'crop') for v in views),
            gain=dict(status='not_evaluated', value=None, requires='paired_crop_policy_diagnostic')),
        override=overrides, rgb_fallback=bool(final.get('rgb_fallback')), heatmaps=heatmaps, views=views,
        execution=dict(tokens=record.get('tokens'), seconds=record.get('elapsed_seconds'), tool_calls=tools['calls'] if available else None),
        evidence=dict(episode_available=available, heatmap_ids=[h['heatmap_id'] for h in heatmaps],
            contribution_ids=memory['contribution_ids']),
        unavailable_reasons=dict(Counter(v['unavailable_reason'] for v in views if v['unavailable_reason'])))

def _summarize(tasks):
    complete = [t for t in tasks if t['classification']['evaluable']]
    tp = sum(t['label'] == 1 and t['prediction'] == 'anomalous' for t in complete)
    tn = sum(t['label'] == 0 and t['prediction'] == 'normal' for t in complete)
    fp = sum(t['label'] == 0 and t['prediction'] == 'anomalous' for t in complete)
    fn = sum(t['label'] == 1 and t['prediction'] == 'normal' for t in complete)
    recall, specificity = _ratio(tp, tp+fn), _ratio(tn, tn+fp)
    heatmaps = {}; override = {}
    keys = sorted({h['family']+'/'+h['input_scope'] for t in tasks for h in t['heatmaps']})
    for key in keys:
        task_values = []
        facts = []
        for task in tasks:
            selected = [h for h in task['heatmaps'] if h['family']+'/'+h['input_scope'] == key]
            if selected:
                views = defaultdict(list)
                for view in task['views']:
                    for h in view['heatmaps']:
                        if h['family']+'/'+h['input_scope'] == key: views[view['view']].append(h)
                task_values.append({metric:_mean(_mean(h[metric] for h in hs) for hs in views.values()) for metric in ('ap', 'auroc')})
                facts.extend(selected)
        heatmaps[key] = dict(ap=_mean(v['ap'] for v in task_values), auroc=_mean(v['auroc'] for v in task_values),
            evaluable_tasks=sum(v['ap'] is not None for v in task_values), maps=len(facts),
            unavailable_reasons=dict(Counter(h['unavailable_reason'] for h in facts if h['unavailable_reason'])))
    for family in ('anomalyvfm', 'anomalydino'):
        selected = [o for t in tasks for o in t['override'] if o['family'] == family]
        evaluable = [o for o in selected if o['evaluable']]
        corrected = sum(o['corrected'] for o in evaluable); harmed = sum(o['harmed'] for o in evaluable)
        override[family] = dict(evaluable_views=len(evaluable), overrides=sum(o['overridden'] for o in evaluable),
            evaluable_tasks=sum(any(o['family'] == family and o['evaluable'] for o in t['override']) for t in tasks),
            corrected=corrected, harmed=harmed, net_corrections=corrected-harmed if evaluable else None,
            corrected_task_mean=_mean(_mean(float(o['corrected']) for o in t['override'] if o['family'] == family and o['evaluable']) for t in tasks),
            harmed_task_mean=_mean(_mean(float(o['harmed']) for o in t['override'] if o['family'] == family and o['evaluable']) for t in tasks),
            rejected_views=sum(o['accepted'] is False for o in selected),
            unavailable_reasons=dict(Counter(o['unavailable_reason'] for o in selected if o['unavailable_reason'])))
        a, b = override[family]['corrected_task_mean'], override[family]['harmed_task_mean']
        override[family]['net_corrections_task_mean'] = a-b if a is not None and b is not None else None
    new_pixels = sum(t['memory']['new_reference_pixels'] for t in tasks)
    risk_pixels = sum(t['memory']['new_anomalous_pixels'] for t in tasks)
    new_tasks = [t for t in tasks if t['memory']['new_contributions'] is not None]
    contribution_ids = [identifier for t in tasks for identifier in t['memory']['contribution_ids']]
    if len(contribution_ids) != len(set(contribution_ids)):
        raise FrozenCodeChanged('A new reference contribution was attributed to more than one task')
    return dict(tasks=len(tasks), task_ids=[t['task_id'] for t in tasks],
        classification=dict(tp=tp, tn=tn, fp=fp, fn=fn, completed_evaluable=len(complete),
            incomplete=sum(t['status'] != 'complete' for t in tasks),
            invalid_predictions=sum(t['status'] == 'complete' and not t['classification']['evaluable'] for t in tasks),
            completion_rate=_ratio(sum(t['status'] == 'complete' for t in tasks), len(tasks)),
            recall=recall, specificity=specificity, false_negative_rate=_ratio(fn, tp+fn),
            false_positive_rate=_ratio(fp, tn+fp), balanced_accuracy=(recall+specificity)/2 if recall is not None and specificity is not None else None),
        localization=dict(box_miou=_mean(t['localization']['box_iou'] for t in tasks if t['label']),
            anomaly_coverage=_mean(t['localization']['anomaly_coverage'] for t in tasks),
            normal_region_fraction=_mean(t['localization']['normal_region_fraction'] for t in tasks),
            evaluable_tasks=sum(t['localization']['anomaly_coverage'] is not None for t in tasks),
            evaluable_views=sum(t['localization']['evaluable_views'] for t in tasks)),
        heatmaps=heatmaps, override=override,
        memory=dict(new_contributions=len(contribution_ids) if new_tasks else None,
            new_features=sum(t['memory']['new_features'] for t in new_tasks) if new_tasks else None,
            independent_objects=len({t['physical_group'] for t in new_tasks if t['memory']['new_contributions']}) if new_tasks else None,
            visual_categories=len({t['visual_category_id'] for t in tasks if t['visual_category_id']}),
            submitted_contamination_task_mean=_mean(t['memory']['submitted_contamination'] for t in tasks),
            new_contamination_task_mean=_mean(t['memory']['new_contamination'] for t in tasks),
            new_contamination_pixel_weighted=_ratio(risk_pixels, new_pixels),
            new_evaluable_reference_pixels=new_pixels, new_anomalous_pixels=risk_pixels,
            affected_tasks=sum((t['memory']['new_contamination'] or 0) > 0 for t in tasks)
                if any(t['memory']['new_contamination'] is not None for t in tasks) else None,
            evaluable_tasks=sum(t['memory']['submitted_contamination'] is not None for t in tasks),
            evaluable_views=sum(t['memory']['submitted_evaluable_views'] for t in tasks),
            dino_available_task_rate=_mean(float(t['memory']['dino_available']) if t['memory']['dino_available'] is not None else None for t in tasks),
            growth_gain=dict(status='not_evaluated', value=None),
            unavailable_reasons=dict(Counter(t['memory']['unavailable_reason'] for t in tasks if t['memory']['unavailable_reason']))),
        crop=dict(calls=sum(t['crop']['calls'] or 0 for t in tasks) if any(t['crop']['trace_available'] for t in tasks) else None,
            trace_evaluable_tasks=sum(t['crop']['trace_available'] for t in tasks),
            unavailable_reasons=dict(Counter(t['crop']['unavailable_reason'] for t in tasks if t['crop']['unavailable_reason'])),
            tasks_with_crop=sum((t['crop']['calls'] or 0) > 0 for t in tasks),
            task_rate=_mean(float(t['crop']['calls'] > 0) for t in tasks if t['crop']['trace_available']),
            seconds=sum(t['crop']['seconds'] or 0 for t in tasks) if any(t['crop']['trace_available'] for t in tasks) else None,
            extra_primitive_operations=sum(t['crop']['extra_primitive_operations'] or 0 for t in tasks)
                if any(t['crop']['trace_available'] for t in tasks) else None,
            anomaly_coverage=_mean(t['crop']['anomaly_coverage'] for t in tasks), gain=dict(status='not_evaluated', value=None)),
        rgb_fallback_tasks=sum(t['rgb_fallback'] for t in tasks),
        execution=dict(tokens=sum(t['execution']['tokens'] or 0 for t in tasks)
                if any(t['execution']['tokens'] is not None for t in tasks) else None,
            seconds=sum(t['execution']['seconds'] or 0 for t in tasks)
                if any(t['execution']['seconds'] is not None for t in tasks) else None,
            tool_calls=sum(t['execution']['tool_calls'] or 0 for t in tasks)
                if any(t['execution']['tool_calls'] is not None for t in tasks) else None),
        unavailable_reasons=dict(sum((Counter(t['unavailable_reasons']) for t in tasks), Counter())))

def _macro(groups, path=()):
    result = {}
    for key in sorted(set().union(*(g.keys() for g in groups))):
        values = [g.get(key) for g in groups]
        if any(isinstance(v, dict) for v in values) and all(v is None or isinstance(v, dict) for v in values):
            result[key] = _macro([v for v in values if v is not None], path+(key,))
        elif key in {'ap','auroc','box_miou','anomaly_coverage','normal_region_fraction','balanced_accuracy',
                     'recall','specificity','false_negative_rate','false_positive_rate','completion_rate','task_rate',
                     'submitted_contamination_task_mean','new_contamination_task_mean','dino_available_task_rate',
                     'corrected_task_mean','harmed_task_mean','net_corrections_task_mean'}:
            result[key] = _mean(values)
    return result

def build(report, scope, sidecar, config):
    _guard(report, scope); _discovery(sidecar); assert_complete(report, scope)
    tasks = [_task(report, row, sidecar['tasks'][row['id']], config) for row in report['records']]
    from harnessad.core.isolation import components
    physical_groups = {}
    for source in sorted({row['source'] for row in scope['rows']}):
        source_rows = [row for row in scope['rows'] if row['source'] == source]
        for group in components(source_rows):
            identity = digest(['source_physical_lineage_v1', source, sorted(row['id'] for row in group)])
            physical_groups.update({row['id']: identity for row in group})
    for task in tasks: task['physical_group'] = physical_groups[task['task_id']]
    groups = {name:_summarize([t for t in tasks if t['category'] == name]) for name in sorted({t['category'] for t in tasks})}
    visual = {name:_summarize([t for t in tasks if t['visual_category_id'] == name])
              for name in sorted({t['visual_category_id'] for t in tasks if t['visual_category_id']})}
    summary = _summarize(tasks)
    macro = _macro(list(groups.values())) if groups else {}
    def replace_rates(target, values):
        for key, value in values.items():
            if isinstance(value, dict): replace_rates(target.setdefault(key, {}), value)
            else: target[key] = value
    replace_rates(summary, macro)
    summary['category_macro'] = macro
    summary['categories'] = len(groups)
    value = dict(version=1, authority=AUTHORITY, advisory_only=True, numeric_gate=False,
        scope=scope['identity'], report_identity=deepcopy(report['identity']),
        report_binding=digest({k:v for k,v in report.items() if k != 'evolution_metrics'}),
        aggregation='view means within task; equal task means within source/canonical_category; category_macro is equal-category; explicit pixel-weighted memory ratio is separate',
        summary=summary, by_category=groups, by_visual_category=visual, tasks=tasks,
        reference_governance=deepcopy(report.get('reference_governance_summary',
            dict(status='unavailable',reason='report_has_no_governed_snapshot_summary'))),
        limitations=['Metric computation does not repair predictions or reference memory; authorized development repair is a separate post-reflection transaction.',
            'Mask-region risk describes submitted RGB, not exact feature contamination.',
            'Missing annotations stay unavailable; task labels are not multi-view labels.',
            'Single-view Box IoU retains its historical enclosing-box definition.',
            'Crop and memory net gains require independent paired replays.'])
    return dict(value, identity=digest(value))

def attach(report, scope, sidecar, config, output):
    value = build(report, scope, sidecar, config)
    path = Path(output).resolve() / 'evolution_metrics.json'
    immutable_json(path, value)
    result = deepcopy(report)
    result['evolution_metrics'] = dict(path=str(path), sha256=sha(path), identity=value['identity'],
        version=value['version'], authority=AUTHORITY, advisory_only=True, numeric_gate=False,
        summary=value['summary'], by_category=value['by_category'], by_visual_category=value['by_visual_category'])
    return result

def read(report, task_id=None):
    _guard(report)
    reference = report.get('evolution_metrics')
    if not reference: return dict(status='unavailable', available=False, reason='legacy_report_without_metrics', value=None)
    path = Path(reference['path'])
    if not path.is_file(): raise FrozenCodeChanged('Evolution metric artifact changed')
    value = read_json(path)
    pass
    if value.get('authority') != AUTHORITY:
        raise FrozenCodeChanged('Evolution metrics belong to another report or authority')
    if task_id is None: return value
    result = next((task for task in value['tasks'] if task['task_id'] == task_id), None)
    if result is None: raise ValueError('Unknown evolution metric task')
    return result

def compact(report):
    if not report.get('evolution_metrics'):
        _guard(report)
        return dict(status='unavailable', available=False, reason='legacy_report_without_metrics', value=None)
    value = read(report)
    result={key:deepcopy(value[key]) for key in ('version','authority','advisory_only','numeric_gate',
        'scope','identity','aggregation','summary','by_category','by_visual_category','limitations')}
    result['reference_governance']=deepcopy(value.get('reference_governance',
        dict(status='unavailable',reason='legacy_metric_artifact')))
    return result
