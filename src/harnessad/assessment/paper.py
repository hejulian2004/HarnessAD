from collections import defaultdict
import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import rankdata

from harnessad.assessment.spatial import read_episode
from harnessad.core.common import FrozenCodeChanged, sha
from harnessad.core.managed_runtime import managed

BINS = 65536
SCORE_MIN, SCORE_MAX = 0., 2.
FAMILIES = ('anomalyvfm', 'anomalydino')
PIXEL_QUANTILE_99 = 'quantile_99'

def validate_pixel_threshold(threshold):
    if threshold is None or threshold == PIXEL_QUANTILE_99:
        return PIXEL_QUANTILE_99
    if isinstance(threshold, dict):
        if set(threshold) != set(FAMILIES):
            raise ValueError('Per-family pixel_threshold must specify both anomalyvfm and anomalydino')
        for family, item in threshold.items():
            upper = 1.0 if family == 'anomalyvfm' else SCORE_MAX
            if type(item) not in (int, float) or not math.isfinite(item) or not 0 <= item <= upper:
                raise ValueError(f'pixel_threshold for {family} must be in [0, {upper}]')
        return threshold
    if type(threshold) not in (int, float) or not math.isfinite(threshold) or not 0 <= threshold <= SCORE_MAX:
        raise ValueError('Set pixel_threshold to quantile_99 or a finite value in [0, 2]')
    return threshold

def resolve_pixel_threshold(threshold, family, valid_scores=None):
    if threshold is None or threshold == PIXEL_QUANTILE_99:
        if valid_scores is None or not len(valid_scores):
            return PIXEL_QUANTILE_99
        return float(np.quantile(valid_scores, 0.99))
    if isinstance(threshold, dict):
        return threshold[family]
    return threshold

def _ratio(value, count):
    return float(value / count) if count else None

def _hist_auc(positive, negative):
    p = positive.astype(np.float64)
    n = negative.astype(np.float64)
    denom = float(p.sum() * n.sum())
    if denom <= 0:
        return None
    correct_order = float(p @ (n.cumsum() - 0.5 * n))
    return correct_order / denom

def _auc(scores, labels):
    if not scores:
        return None
    labels = np.asarray(labels, dtype=bool)
    positive = int(labels.sum())
    negative = len(labels) - positive
    if positive == 0 or negative == 0:
        return None
    ranks = rankdata(scores, method='average')
    return _ratio(ranks[labels].sum() - positive * (positive + 1) / 2, positive * negative)

def _empirical_cdf(values):
    if not values:
        return np.asarray([], dtype=np.float64)
    return rankdata(np.asarray(values, dtype=np.float64), method='average') / len(values)

def _view_boxes(final, root):
    for view in final.get('views') or ():
        if view.get('root_image_id') == root or view.get('view_id') == root:
            return list(view.get('boxes') or ())
    return [item['box'] for item in final.get('findings') or ()
            if (item.get('root_image_id') == root or item.get('view_id') == root) and item.get('box')]

def _grounding_metrics(boxes, truth):
    height, width = truth.shape
    pred = np.zeros((height, width), dtype=bool)
    center_hit = False
    for box in boxes:
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        x1, y1, x2, y2 = box
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in (x1, y1, x2, y2)):
            continue
        ix1, iy1 = max(0, math.floor(x1)), max(0, math.floor(y1))
        ix2, iy2 = min(width, math.ceil(x2)), min(height, math.ceil(y2))
        if ix1 >= ix2 or iy1 >= iy2:
            continue
        pred[iy1:iy2, ix1:ix2] = True
        cx = min(width - 1, max(0, int((x1 + x2) / 2)))
        cy = min(height - 1, max(0, int((y1 + y2) / 2)))
        if truth[cy, cx]:
            center_hit = True
    overlap = int((pred & truth).sum())
    total = int(truth.sum())
    return overlap > 0, center_hit, float(overlap / total) if total else 0.0

def _mask(view, shape, label):
    filename = view.get('mask')
    if filename:
        if not managed() and (not view.get('mask_sha256') or sha(filename) != view['mask_sha256']):
            raise FrozenCodeChanged('Scoring mask hash differs from the declared inventory')
        with Image.open(filename) as image:
            mask = np.array(image.convert('L')) > 0
        if mask.shape != shape:
            raise ValueError('Pixel truth must use original image coordinates')
        return mask
    return np.zeros(shape, dtype=bool) if label == 0 else None

def _map(heatmap_id, root_id, resources, observations):
    matches = [item for item in observations if item['heatmap_id'] == heatmap_id
               and item['root_image_id'] == root_id and item['input_scope'] == 'full_image']
    if not matches:
        raise FrozenCodeChanged('Selected heatmap has no matching detector event')
    event = matches[-1]
    resource = resources[heatmap_id]
    if resource['kind'] != 'heatmap' or (not managed() and sha(resource['path']) != resource['sha256']):
        raise FrozenCodeChanged('Selected continuous heatmap hash changed')
    values = np.load(resource['path'], allow_pickle=False)
    valid_resource = resources[event['valid_id']]
    if not managed() and sha(valid_resource['path']) != valid_resource['sha256']:
        raise FrozenCodeChanged('Selected heatmap validity mask hash changed')
    valid = np.load(valid_resource['path'], allow_pickle=False)
    if (values.ndim != 2 or values.shape != valid.shape or valid.dtype != np.bool_
            or not np.isfinite(values).all() or not valid.any()):
        raise ValueError('Invalid continuous heatmap or validity geometry for scoring')
    return event, values, valid

def score(dataset, rows, results, threshold=PIXEL_QUANTILE_99):
    if dataset != 'visa-dr':
        threshold = validate_pixel_threshold(threshold)
    if not managed() and [item['task_id'] for item in results] != [row['id'] for row in rows]:
        raise FrozenCodeChanged('Scoring receipts must match the original inventory in order')
    counts = dict(tp=0, fp=0, tn=0, fn=0, incomplete=0)
    image_scores, raw_max_scores, image_labels, selected_task_families, provenance = [], [], [], [], []
    all_vfm_scores, all_dino_scores, all_task_labels = [], [], []
    used_image_families = set()
    any_mixed_view_task = False
    positive = np.zeros(BINS, dtype=np.int64)
    negative = np.zeros(BINS, dtype=np.int64)
    category_hist = defaultdict(lambda: [np.zeros(BINS, dtype=np.int64), np.zeros(BINS, dtype=np.int64)])
    view_pixel_accs = []
    covered_views = pixel_correct = 0
    turns_list, tools_list, tokens_list = [], [], []
    crop_used_count = enhance_used_count = 0
    tp_box_hits = tp_center_hits = tp_eval_count = 0
    tp_pixel_recalls = []
    family_stats = {
        family: dict(
            task_scores=[], task_labels=[],
            view_scores=[], view_labels=[],
            positive=np.zeros(BINS, dtype=np.int64),
            negative=np.zeros(BINS, dtype=np.int64),
            covered_views=0, pixel_correct=0,
        )
        for family in FAMILIES
    }
    for row, result in zip(rows, results):
        if result['terminal'] != 'complete':
            counts['incomplete'] += 1
            continue
        final = result['final']
        label = row['label']
        predicted = final['judgment'] == 'anomalous'
        counts[('t' if predicted == bool(label) else 'f') + ('p' if predicted else 'n')] += 1
        resources, state, events = read_episode(Path(result['episode']))
        if state:
            turns_list.append(int(state.get('turn', 0)))
            usage = state.get('usage') or {}
            tokens_list.append(int(usage.get('prompt_tokens', 0)) + int(usage.get('completion_tokens', 0)))
            tool_events = [item['value'] for item in events if item['kind'] == 'tool_result']
            non_sub_names = [
                (ev.get('action') or {}).get('name')
                for ev in tool_events
                if (ev.get('action') or {}).get('name') not in (None, 'submit_inspection')
            ]
            tools_list.append(len(non_sub_names) if tool_events else int(state.get('tool_calls', 0)))
            if any(name in ('crop', 'detect_crop') for name in non_sub_names):
                crop_used_count += 1
            if any(name == 'enhance' for name in non_sub_names):
                enhance_used_count += 1
        task_views = [row, *row.get('views', [])]
        if dataset == 'visa-dr':
            if predicted and label == 1 and state.get('roots') and len(task_views) == len(state['roots']):
                for root, view in zip(state['roots'], task_views):
                    if not view.get('mask') or root not in resources:
                        continue
                    truth = _mask(view, tuple(resources[root]['shape'][:2]), 1)
                    if truth is not None and truth.any():
                        hit, center, rec_px = _grounding_metrics(_view_boxes(final, root), truth)
                        tp_box_hits += int(hit)
                        tp_center_hits += int(center)
                        tp_pixel_recalls.append(rec_px)
                        tp_eval_count += 1
            continue
        observations = [item['value'] for item in events if item['kind'] == 'detector_observation'
                        and item['value'].get('status') == 'ok']
        selected = final.get('selected_heatmaps') or {}
        task_scores = []
        task_raw_max = []
        task_families = set()
        task_vfm_views = []
        task_dino_views = []
        if len(task_views) != len(state['roots']):
            raise FrozenCodeChanged('Scoring view count changed')
        category_key = str(row.get('canonical_category', row.get('category', 'default'))).strip().casefold()
        for root, view in zip(state['roots'], task_views):
            full_obs_by_family = {}
            for obs in observations:
                if (obs.get('root_image_id') == root and obs.get('input_scope') == 'full_image'
                        and type(obs.get('image_score')) in (int, float) and math.isfinite(obs['image_score'])):
                    full_obs_by_family[obs.get('family')] = float(obs['image_score'])
            if 'anomalyvfm' in full_obs_by_family:
                task_vfm_views.append(full_obs_by_family['anomalyvfm'])
            if 'anomalydino' in full_obs_by_family:
                task_dino_views.append(full_obs_by_family['anomalydino'])
            selected_id = selected.get(root)
            if not selected_id:
                continue
            event, values, valid = _map(selected_id, root, resources, observations)
            image_score = event['image_score']
            family = event['family']
            if not managed() and event['score_fact']['geometry']['source_root_pixel_sha256'] != view['pixel_sha256']:
                raise FrozenCodeChanged('Selected score or map does not match the registered original view')
            if (values.shape != tuple(resources[root]['shape'][:2])
                    or type(image_score) not in (int, float) or not math.isfinite(image_score)):
                raise FrozenCodeChanged('Selected score or map does not match the registered original view')
            valid_scores = values[valid]
            raw_max = float(valid_scores.max())
            task_scores.append(image_score)
            task_raw_max.append(raw_max)
            task_families.add(family)
            native_label = view.get('label', 0 if label == 0 else None)
            if len(task_views) == 1:
                native_label = label
            family_bucket = family_stats.get(family)
            if family_bucket is not None and native_label in (0, 1):
                family_bucket['view_scores'].append(image_score)
                family_bucket['view_labels'].append(native_label)
            truth = _mask(view, values.shape, native_label)
            if predicted and label == 1 and truth is not None and truth.any():
                hit, center, rec_px = _grounding_metrics(_view_boxes(final, root), truth)
                tp_box_hits += int(hit)
                tp_center_hits += int(center)
                tp_pixel_recalls.append(rec_px)
                tp_eval_count += 1
            provenance.append(dict(task_id=row['id'], view_id=view['id'], heatmap=selected_id,
                                   map_sha256=resources[selected_id].get('sha256'), detector=family,
                                   asset_identity=event['asset_identity'], image_score=image_score,
                                   raw_heatmap_max=raw_max, pixel_truth=truth is not None))
            if truth is None:
                continue
            valid_labels = truth[valid]
            if valid_scores.min() < SCORE_MIN - 1e-5 or valid_scores.max() > SCORE_MAX + 1e-5:
                raise ValueError('Continuous anomaly map outside the declared [0, 2] scoring range')
            bins = ((np.clip(valid_scores, SCORE_MIN, SCORE_MAX) / SCORE_MAX) * (BINS - 1)).astype(np.int64)
            pos_hist = np.bincount(bins[valid_labels], minlength=BINS)
            neg_hist = np.bincount(bins[~valid_labels], minlength=BINS)
            view_thr = resolve_pixel_threshold(threshold, family, valid_scores)
            correct_px = int(np.count_nonzero((valid_scores >= view_thr) == valid_labels))
            view_pixel_accs.append(correct_px / len(valid_scores))
            positive += pos_hist
            negative += neg_hist
            category_hist[category_key][0] += pos_hist
            category_hist[category_key][1] += neg_hist
            pixel_correct += correct_px
            covered_views += 1
            if family_bucket is not None:
                family_bucket['positive'] += pos_hist
                family_bucket['negative'] += neg_hist
                family_bucket['pixel_correct'] += correct_px
                family_bucket['covered_views'] += 1
        if len(task_scores) == len(task_views):
            used_image_families.update(task_families)
            sole_family = next(iter(task_families)) if len(task_families) == 1 else None
            if sole_family is not None:
                if sole_family in family_stats:
                    family_stats[sole_family]['task_scores'].append(max(task_scores))
                    family_stats[sole_family]['task_labels'].append(label)
            else:
                any_mixed_view_task = True
            image_scores.append(max(task_scores))
            raw_max_scores.append(max(task_raw_max))
            image_labels.append(label)
            selected_task_families.append(sole_family)
            all_vfm_scores.append(max(task_vfm_views) if len(task_vfm_views) == len(task_views) else None)
            all_dino_scores.append(max(task_dino_views) if len(task_dino_views) == len(task_views) else None)
            all_task_labels.append(label)
    tp, fp, tn, fn = (counts[key] for key in ('tp', 'fp', 'tn', 'fn'))
    completed = tp + fp + tn + fn
    acc = _ratio(tp + tn, completed)
    prec = _ratio(tp, tp + fp)
    rec = _ratio(tp, tp + fn)
    f1 = _ratio(2 * tp, 2 * tp + fp + fn)
    f2 = (5 * prec * rec / (4 * prec + rec)) if (prec is not None and rec is not None and (4 * prec + rec) > 0) else None
    avg = ((acc + prec + rec + f1) / 4) if all(v is not None for v in (acc, prec, rec, f1)) else None
    binary = dict(counts, accuracy=acc, precision=prec, recall=rec, f1=f1, f2=f2, avg=avg,
                  planned=len(rows), completed=completed, coverage=_ratio(completed, len(rows)))
    efficiency = dict(
        turns_mean=float(np.mean(turns_list)) if turns_list else None,
        turns_median=float(np.median(turns_list)) if turns_list else None,
        turns_p90=float(np.percentile(turns_list, 90)) if turns_list else None,
        tools_per_image=float(np.mean(tools_list)) if tools_list else None,
        crop_rate=_ratio(crop_used_count, len(turns_list)),
        enhance_rate=_ratio(enhance_used_count, len(turns_list)),
        tokens_mean=float(np.mean(tokens_list)) if tokens_list else None,
        iet_count=counts['incomplete'],
    )
    grounding = dict(
        box_hit=_ratio(tp_box_hits, tp_eval_count),
        center_point=_ratio(tp_center_hits, tp_eval_count),
        pixel_recall=float(np.mean(tp_pixel_recalls)) if tp_pixel_recalls else None,
        evaluated_tp=tp_eval_count,
    )
    report = dict(status='complete', dataset=dataset, binary=binary, efficiency=efficiency, grounding=grounding)
    if dataset != 'visa-dr':
        by_detector = {}
        used_pixel_families = set()
        for family, bucket in family_stats.items():
            family_pixels = int(bucket['positive'].sum() + bucket['negative'].sum())
            if bucket['covered_views'] > 0:
                used_pixel_families.add(family)
            family_thr = resolve_pixel_threshold(threshold, family)
            by_detector[family] = dict(
                image_auroc=_auc(bucket['task_scores'], bucket['task_labels']),
                scored_tasks=len(bucket['task_scores']),
                view_auroc=_auc(bucket['view_scores'], bucket['view_labels']),
                scored_image_views=len(bucket['view_scores']),
                pixel=dict(
                    auroc=_hist_auc(bucket['positive'], bucket['negative']),
                    accuracy=_ratio(bucket['pixel_correct'], family_pixels),
                    scored_views=bucket['covered_views'],
                    scored_pixels=family_pixels,
                    threshold=family_thr,
                ),
            )
        mixed_image = len(used_image_families) > 1 or any_mixed_view_task
        mixed_pixel = len(used_pixel_families) > 1
        total_pixels = int(positive.sum() + negative.sum())
        category_aurocs = [auc for pos_h, neg_h in category_hist.values()
                           if (auc := _hist_auc(pos_h, neg_h)) is not None]
        macro_pixel_auroc = float(sum(category_aurocs) / len(category_aurocs)) if category_aurocs else _hist_auc(positive, negative)
        mean_pixel_acc = float(sum(view_pixel_accs) / len(view_pixel_accs)) if view_pixel_accs else _ratio(pixel_correct, total_pixels)
        dino_indices = [idx for idx, val in enumerate(all_dino_scores) if val is not None]
        online_dino_auroc = _auc([all_dino_scores[idx] for idx in dino_indices],
                                 [all_task_labels[idx] for idx in dino_indices])
        vfm_indices = [idx for idx, val in enumerate(all_vfm_scores) if val is not None]
        vfm_cdfs = dict(zip(vfm_indices, _empirical_cdf([all_vfm_scores[idx] for idx in vfm_indices])))
        dino_cdfs = dict(zip(dino_indices, _empirical_cdf([all_dino_scores[idx] for idx in dino_indices])))
        fused_scores, fused_labels = [], []
        for idx, lbl in enumerate(all_task_labels):
            has_vfm, has_dino = idx in vfm_cdfs, idx in dino_cdfs
            if has_vfm and has_dino:
                fused_scores.append(0.5 * (float(vfm_cdfs[idx]) + float(dino_cdfs[idx])))
                fused_labels.append(lbl)
            elif has_vfm:
                fused_scores.append(float(vfm_cdfs[idx]))
                fused_labels.append(lbl)
            elif has_dino:
                fused_scores.append(float(dino_cdfs[idx]))
                fused_labels.append(lbl)
        cdf_fusion_auroc = _auc(fused_scores, fused_labels)
        by_sel_family = defaultdict(list)
        for idx, fam in enumerate(selected_task_families):
            if fam is not None:
                by_sel_family[fam].append(idx)
        sel_cdf_map = {}
        for fam, idxs in by_sel_family.items():
            for idx, cdf_val in zip(idxs, _empirical_cdf([image_scores[i] for i in idxs])):
                sel_cdf_map[idx] = float(cdf_val)
        selected_family_cdf_auroc = _auc(
            [sel_cdf_map[idx] for idx in sorted(sel_cdf_map)],
            [image_labels[idx] for idx in sorted(sel_cdf_map)],
        )
        image_block = dict(
            auroc=_auc(image_scores, image_labels),
            raw_heatmap_max_auroc=_auc(raw_max_scores, image_labels),
            online_dino_auroc=online_dino_auroc,
            cdf_fusion_auroc=cdf_fusion_auroc,
            selected_family_cdf_auroc=selected_family_cdf_auroc,
            accuracy=binary['accuracy'],
            scored=len(image_scores),
            planned=len(rows),
            mixed_detectors=mixed_image,
            detectors=sorted(used_image_families),
        )
        pixel_block = dict(
            auroc=macro_pixel_auroc,
            pooled_auroc=_hist_auc(positive, negative),
            accuracy=mean_pixel_acc,
            scored_views=covered_views,
            planned_views=sum(1 + len(row.get('views', [])) for row in rows),
            scored_pixels=total_pixels,
            threshold=threshold,
            mixed_detectors=mixed_pixel,
            detectors=sorted(used_pixel_families),
            method='fixed_histogram_approximation',
            bins=BINS,
            range=[SCORE_MIN, SCORE_MAX],
        )
        report.update(
            image=image_block,
            pixel=pixel_block,
            by_detector=by_detector,
            evidence=provenance,
        )
    return report
