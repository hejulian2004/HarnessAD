import fcntl
import math
import os
import shutil
from pathlib import Path
import tempfile

import numpy as np

from harnessad.core.common import FrozenCodeChanged, digest
from harnessad.core.data import pixel_hash
from harnessad.core.file_integrity import IMMUTABLE_FILES, verify_file
from harnessad.core.managed_runtime import managed

PROTOCOL = 'harnessad_visual_memory_v1'
MASK_FAMILIES = frozenset({'anomalyvfm', 'anomalydino'})

def confidence(value):
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError('Decision confidence must be a finite number between 0 and 1')
    return float(value)

def _validate_mask_scalar(threshold):
    if type(threshold) not in (int, float) or not math.isfinite(threshold) or threshold < 0:
        raise ValueError('Anomaly mask threshold must be a finite, nonnegative native-map value')
    return threshold

def resolve_mask_threshold(threshold, family=None):
    if isinstance(threshold, dict):
        if set(threshold) != MASK_FAMILIES:
            raise ValueError('Per-family anomaly_mask_threshold must specify both anomalyvfm and anomalydino')
        for item in threshold.values():
            _validate_mask_scalar(item)
        if family is not None:
            if family not in threshold:
                raise ValueError(f'Unknown detector family for anomaly mask threshold: {family!r}')
            return threshold[family]
        return threshold
    return _validate_mask_scalar(threshold)

def memory_policy(config):
    value = config.get('paper_memory')
    if not isinstance(value, dict) or set(value) != {
        'normal_confidence_threshold', 'anomaly_mask_threshold', 'role',
    }:
        raise ValueError('Specify paper_memory normal_confidence_threshold, anomaly_mask_threshold and role')
    confidence(value['normal_confidence_threshold'])
    resolve_mask_threshold(value['anomaly_mask_threshold'])
    if value['role'] not in ('inference', 'adaptation_source'):
        raise ValueError('Visual memory role must be inference or adaptation_source')
    return dict(value)

def validate_scope(config, sample):
    policy = memory_policy(config)
    if policy['role'] != 'adaptation_source':
        return
    private_roles = {'private', 'acceptance', 'test'}
    if config.get('_reference_stage') == 'test' or any(
            view.get('split', sample.get('split')) != 'train' or view.get('private')
            or view.get('role') in private_roles for view in [sample, *sample.get('views', [])]):
        raise ValueError('Adaptation memory requires a train-only detection scope')

def memory_category_key(sample):
    dataset = str(sample['source']).strip().casefold()
    product = str(sample.get('canonical_category', sample['category'])).strip().casefold()
    return dataset, product

def category_for(store, snapshot, sample):
    dataset = sample['source']
    product = sample.get('canonical_category', sample['category'])
    dataset_key, product_key = memory_category_key(sample)
    name = 'dataset-product-' + digest([dataset_key, product_key])
    return store.category(snapshot, name=name, description=f'{dataset} / {product}')

def normalize_anomaly_boxes(boxes, shape):
    height, width = shape[:2]
    if not isinstance(boxes, list):
        raise ValueError('Anomaly boxes must be a list')
    normalized = []
    for box in boxes:
        if (not isinstance(box, list) or len(box) != 4 or any(
                type(value) not in (int, float) or (type(value) is float and not math.isfinite(value))
                for value in box)):
            raise ValueError('Invalid anomaly box coordinates')
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError('Anomaly box outside the original view')
        normalized.append([math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2)])
    return normalized

def complementary_crops(available, size, minimum):
    if available.ndim != 2 or available.dtype != bool or not 0 < minimum <= size:
        raise ValueError('Invalid normal-pixel mask or crop size')
    height, width = available.shape
    blocked = np.pad((~available).astype(np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    result = []

    def subdivide(x0, y0, x1, y1):
        w, h = x1 - x0, y1 - y0
        if min(w, h) < minimum:
            return
        count = blocked[y1, x1] - blocked[y0, x1] - blocked[y1, x0] + blocked[y0, x0]
        if count == 0:
            result.append([x0, y0, x1, y1])
        elif count < w * h:
            if w >= 2 * minimum and (w >= h or h < 2 * minimum):
                split = x0 + w // 2
                subdivide(x0, y0, split, y1)
                subdivide(split, y0, x1, y1)
            elif h >= 2 * minimum:
                split = y0 + h // 2
                subdivide(x0, y0, x1, split)
                subdivide(x0, split, x1, y1)

    for y in range(0, height, size):
        for x in range(0, width, size):
            subdivide(x, y, min(x + size, width), min(y + size, height))
    return result

def _stage_asset(store, resource):
    source = Path(resource['path'])
    checksum = resource['sha256']
    if not managed():
        verify_file(source, checksum, cache=IMMUTABLE_FILES)
    folder = store.root / 'visual_assets'
    folder.mkdir(exist_ok=True)
    key = f"{source.parent.name}-{resource['id']}" if managed() else checksum
    target = folder / (key + source.suffix)
    with (folder / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not target.exists():
            fd, temporary = tempfile.mkstemp(prefix='.asset-', dir=folder)
            try:
                with os.fdopen(fd, 'wb') as sink, source.open('rb') as stream:
                    shutil.copyfileobj(stream, sink)
                    sink.flush()
                    os.fsync(sink.fileno())
                if not managed():
                    verify_file(temporary, checksum)
                os.replace(temporary, target)
                directory_fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
            finally:
                Path(temporary).unlink(missing_ok=True)
        if not managed():
            verify_file(target, checksum, cache=IMMUTABLE_FILES)
    return dict(path=str(target.relative_to(store.root)), sha256=checksum, resource_id=resource['id'])

def _anomaly_arrays(episode, state, root, selected, metadata):
    observed = next((row for row in state.get('online_observations', [])
                     if row['heatmap_id'] == selected and row['image_id'] == root['id']
                     and row['input_scope'] == 'full_image'), None)
    if observed is None:
        raise FrozenCodeChanged('Selected detector evidence is outside the accepted original view')
    heatmap = episode.get(selected, 'heatmap')
    valid = episode.get(observed['valid_id'], 'valid')
    if (heatmap['source_image_id'] != root['id'] or heatmap['root_id'] != root['id']
            or valid['root_id'] != root['id'] or valid['heatmap_id'] != selected
            or heatmap['to_root'] != root['to_root'] or valid['to_root'] != root['to_root']
            or not managed() and
            observed['score_fact']['geometry']['source_root_pixel_sha256'] != metadata['pixel_sha256']):
        raise FrozenCodeChanged('Anomaly-map geometry or pixel lineage changed')
    if not managed():
        for asset in (heatmap, valid):
            verify_file(asset['path'], asset['sha256'], cache=IMMUTABLE_FILES)
    scores = episode.array(selected, 'heatmap')
    valid_pixels = episode.array(valid['id'], 'valid')
    if (scores.shape != tuple(root['shape'][:2]) or valid_pixels.shape != scores.shape
            or valid_pixels.dtype != bool or not np.isfinite(scores).all()):
        raise FrozenCodeChanged('Selected continuous anomaly map or validity mask changed')
    return observed, heatmap, valid, scores, valid_pixels

def plan_view(session, final, view, root, metadata):
    policy = memory_policy(session.config)
    score = confidence(view['confidence'])
    threshold_met = score >= policy['normal_confidence_threshold']
    photos = session.episode
    height, width = root['shape'][:2]
    if not managed() and pixel_hash(photos.array(root['id'], 'image')) != metadata['pixel_sha256']:
        raise FrozenCodeChanged('Visual memory source pixels changed')
    normal = view['judgment'] == 'normal'
    split = session.sample.get('split')
    if policy['role'] == 'adaptation_source' and (
        split != 'train' or metadata.get('split', split) != 'train'
        or session.config.get('_reference_stage') == 'test'
    ):
        raise ValueError('Only authorized train views can contribute adaptation memory')

    boxes = []
    confirmed_boxes = []
    excluded_anomaly_pixels = 0
    selection = None
    gap = None
    selected_id = final['selected_heatmaps'][root['id']]
    if normal:
        if threshold_met:
            boxes = [[0, 0, width, height]]
        else:
            gap = 'normal_confidence_below_threshold'
    elif selected_id is None:
        gap = 'no_accepted_original_frame_anomaly_map'
    else:
        observed, map_asset, valid_asset, scores, valid_pixels = _anomaly_arrays(
            photos, session.state, root, selected_id, metadata)
        mask_threshold = resolve_mask_threshold(policy['anomaly_mask_threshold'], observed['family'])
        foreground = (scores >= mask_threshold) & valid_pixels
        if not valid_pixels.any():
            gap = 'selected_map_has_no_valid_pixels'
        else:
            selection = dict(map=_stage_asset(session.store, map_asset),
                             valid=_stage_asset(session.store, valid_asset),
                             family=observed['family'], model_id=observed['model_id'],
                             asset_identity=observed['asset_identity'], image_score=observed['image_score'],
                             predicted_anomaly_pixels=int(foreground.sum()))
            try:
                confirmed_boxes = normalize_anomaly_boxes(view.get('boxes'), root['shape'])
            except ValueError:
                gap = 'invalid_original_view_anomaly_boxes'
            else:
                if not confirmed_boxes:
                    gap = 'no_confirmed_original_view_anomaly_boxes'
                else:
                    for x1, y1, x2, y2 in confirmed_boxes:
                        foreground[y1:y2, x1:x2] = True
                    excluded_anomaly_pixels = int((valid_pixels & foreground).sum())
                    if not threshold_met:
                        gap = 'anomaly_complement_confidence_below_threshold'
                    else:
                        boxes = complementary_crops(valid_pixels & ~foreground, session.options['crop_size'],
                                                      session.options['minimum_crop'])
                        if not boxes:
                            gap = 'no_valid_complement_crop'

    members = []
    if boxes:
        members.append('normal')
    if selection is not None:
        members.append('anomaly')
    lineage = session.sample['host_lineage']
    if not isinstance(lineage, list) or not lineage:
        raise FrozenCodeChanged('Visual memory needs physical-object and pixel lineage')
    source_image = os.path.realpath(metadata['image']) if metadata.get('image') else None
    item = dict(protocol=PROTOCOL, dataset=session.sample['source'],
                category=session.sample.get('canonical_category', session.sample['category']),
                task_id=session.sample['id'], view_id=metadata['id'],
                object_id=session.sample.get('object_id'), source_image=source_image,
                split=split, lineage=lineage, image_sha256=metadata.get('sha256'),
                pixel_sha256=metadata.get('pixel_sha256'),
                judgment=view['judgment'], confidence=score, policy=policy, members=members,
                rgb=_stage_asset(session.store, root) if members else None, anomaly=selection,
                normal_regions=boxes, confirmed_anomaly_boxes=confirmed_boxes, evidence_gap=gap)
    item['identity'] = f"{photos.folder.name}:{metadata['id']}" if managed() else digest(item)
    covered = sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in boxes)
    return item, dict(covered_pixels=covered, uncovered_pixels=width*height-covered, excluded_boxes=confirmed_boxes,
                      excluded_anomaly_pixels=excluded_anomaly_pixels)
