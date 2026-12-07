import json
import math

import numpy as np

from harnessad.core.common import FrozenCodeChanged
from harnessad.inspection.decision import visible_images
from harnessad.inspection.submission_contract import reject, violation

def _valid_registered_map(episode, observation):
    root_id = observation['root_image_id']
    heatmap = episode.get(observation['heatmap_id'], 'heatmap')
    valid = episode.get(observation['valid_id'], 'valid')
    overlay = episode.get(observation['overlay_id'], 'image')
    root = episode.get(root_id, 'image')
    if (heatmap['source_image_id'] != root_id or heatmap['root_id'] != root_id
            or heatmap['input_scope'] != 'full_image' or heatmap['model_id'] != observation['model_id']
            or heatmap['provenance']['image_score'] != observation['image_score']
            or valid['root_id'] != root_id or valid['heatmap_id'] != heatmap['id']
            or valid['model_id'] != heatmap['model_id'] or overlay['root_id'] != root_id
            or overlay['parent_id'] != root_id or overlay['display'] != 'heatmap_overlay'
            or any(resource['to_root'] != root['to_root'] for resource in (heatmap, valid, overlay))):
        raise FrozenCodeChanged('Registered heatmap, score or delivery no longer matches its original view')
    scores = np.load(heatmap['path'], allow_pickle=False, mmap_mode='r')
    valid_pixels = np.load(valid['path'], allow_pickle=False, mmap_mode='r')
    return (scores.shape == tuple(root['shape'][:2]) == valid_pixels.shape
            and scores.dtype.kind in 'iuf' and np.isfinite(scores).all()
            and valid_pixels.dtype == bool and valid_pixels.any())

def _view_judgments(executor, args, roots, action):
    views = args.get('views')
    if views is None and len(roots) == 1:
        judgments = {next(iter(roots)): args.get('judgment')}
    else:
        judgments = {executor.episode.resolve_resource_id(view['root_image_id']): view['judgment']
                     for view in views or []}
    if (set(judgments) != roots or (views is not None and len(judgments) != len(views))
            or any(judgment not in ('normal', 'anomalous') for judgment in judgments.values())):
        reject(executor, args, [violation('submission.heatmap_view_judgments',
            'Provide a binary judgment for every original image before selecting its heatmap',
            path=['views'], actions=[action], evidence=executor.roots)])
    return judgments

def validate_selection(executor, args):
    episode = executor.episode
    roots = set(executor.roots)
    field = 'selected_heatmaps'
    supplied = args[field]
    paper = 'paper_memory' in executor.config
    selected = {episode.resolve_resource_id(root): (None if heatmap is None else episode.resolve_resource_id(heatmap))
                for root, heatmap in supplied.items()}
    action = dict(tool='submit_inspection', instruction='Specify one observed full-image heatmap ID for each original image ID.')
    if set(selected) != roots or len(selected) != len(supplied):
        reject(executor, args, [violation('submission.heatmap_roots',
            'Select exactly one heatmap for every original image', path=[field],
            actions=[action], evidence=executor.roots)])

    visible = visible_images(episode)
    candidates = {root: {} for root in executor.roots}
    agent_judgment_roots = set()
    if paper:
        judgments = _view_judgments(executor, args, roots, action)
        agent_judgment_roots = {
            view['root_image_id'] for view in args.get('decision_receipt', {}).get('views', ())
            if (consensus := view.get('initial_detector_consensus')) and consensus['host_judgment'] is None
        }
        supplied_reviews = args.get('detector_reviews', [])
        reviews = {episode.resolve_resource_id(row['heatmap_id']): row['accepted'] for row in supplied_reviews}
        if len(reviews) != len(supplied_reviews):
            reject(executor, args, [violation('submission.unique_reviews',
                'Provide a single review for each registered heatmap', path=['detector_reviews'], actions=[action])])
    for raw, in episode.db.select('events', ('value',), where=lambda row: row['kind']=='detector_observation'):
        value = json.loads(raw)
        root = value.get('root_image_id')
        if (value['status'] != 'ok' or root not in roots or value['image_id'] != root
                or value['input_scope'] != 'full_image' or value['overlay_id'] not in visible):
            continue
        heatmap = value['heatmap_id']
        score = value.get('image_score')
        if paper and (reviews.get(heatmap) is not True or root not in visible or type(score) not in (int, float)
                      or not math.isfinite(score) or not _valid_registered_map(episode, value)):
            continue
        candidates[root][heatmap] = score

    errors = []
    for root, heatmap in selected.items():
        eligible = candidates[root]
        if paper:
            evidence = [dict(heatmap_id=key, image_score=score)
                        for key, score in sorted(eligible.items(), key=lambda item: (-item[1], item[0]))]
        else:
            evidence = sorted(eligible)
        if heatmap not in eligible:
            actions = [action] if eligible else [dict(tool='detect', arguments=dict(image_id=root),
                instruction='Run an eligible catalog detector on this original image and inspect the returned overlay.')]
            message = ('Select a valid, delivered and accepted full-image detector heatmap for this original image'
                       if paper else 'Select a delivered full-image detector heatmap for this original image')
            errors.append(violation('submission.delivered_full_image_heatmap',
                message, root=root, path=[field, root], actions=actions, evidence=evidence))
        elif (paper and judgments[root] == 'anomalous' and root not in agent_judgment_roots
              and eligible[heatmap] < max(eligible.values())):
            errors.append(violation('submission.highest_anomaly_image_score',
                'Select an eligible full-image heatmap with the highest registered image_score for this anomalous view',
                root=root, path=[field, root], evidence=evidence,
                actions=[dict(tool='submit_inspection',
                              instruction='Select an eligible heatmap tied for the highest registered image_score.')]))
    reject(executor, args, errors)
    return selected
