import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

from harnessad.core.common import FrozenCodeChanged, contained, digest, read_json, sha, source_identity, write_json
from harnessad.core.data import pixel_hash, source_aliases
from harnessad.core.file_integrity import verify_file
from harnessad.core.json_store import JsonStore
from harnessad.models.visual_memory import PROTOCOL as MEMORY_PROTOCOL, resolve_mask_threshold

SNAPSHOT_PROTOCOL = 'harnessad_vfm_pseudo_labels_v1'
EXPERIMENT_SNAPSHOT = 'harnessad_vfm_pseudo_labels_v2'
REQUEST_PROTOCOL = 'harnessad_vfm_adaptation_v1'
SELF_ADAPTATION_PROTOCOL = 'harnessad_vfm_prediction_adaptation_v1'
ADAPTATION_EXPOSURE_PROTOCOL = 'harnessad_vfm_adaptation_exposure_v1'

def _sealed(value):
    return dict(value, identity=digest(value))

def _verify(value, protocol):
    if (not isinstance(value, dict) or value.get('protocol') != protocol
            or value.get('identity') != digest({k: v for k, v in value.items() if k != 'identity'})):
        raise FrozenCodeChanged(f'Invalid {protocol} identity')
    return value

def _asset_path(root, asset, *, checked=True):
    if not isinstance(asset, dict) or not isinstance(asset.get('path'), str):
        raise ValueError('Missing visual-memory asset')
    path = contained(root, asset['path'])
    if checked:
        verify_file(path, asset['sha256'])
    return path

def _memory_records(store, revision, *, checked=True):
    db = JsonStore(store/'references.json', readonly=True)
    try:
        if checked:
            identity, = db.select('meta', ('value',), where=lambda row: row['key'] == 'identity').fetchone()
        commits = db.select('commits', ('revision', 'task', 'binding', 'value'), order=('revision',))
    finally:
        db.close()
    maximum = commits[-1][0] if commits else 0
    if revision is None:
        revision = maximum
    if type(revision) != int or not 0 <= revision <= maximum:
        raise ValueError('Unknown visual memory revision')
    selected = [row for row in commits if row[0] <= revision]
    available = []
    forbidden = set()
    for number, task, _, raw in selected:
        receipt = json.loads(raw)
        if checked and (receipt.get('status') != 'committed' or receipt.get('task') != task
                        or receipt.get('revision') != number):
            raise FrozenCodeChanged('Reference commit provenance changed')
        if receipt.get('status') != 'committed':
            continue
        for row in receipt.get('visual_memory', []):
            if checked:
                _verify(row, MEMORY_PROTOCOL)
            if row['policy']['role'] == 'adaptation_source' and row['split'] == 'train':
                available.append(row)
            else:
                forbidden.update(row['lineage'])
    if any(forbidden.intersection(row['lineage']) for row in available):
        raise ValueError('Adaptation data overlap another authority by physical object or pixel lineage')
    if not checked:
        return available, dict(store=str(store), revision=revision, roles=['adaptation_source', 'train'])
    stem = dict(store_id=json.loads(identity)['store_id'], revision=revision,
                commits=digest(selected), roles=['adaptation_source', 'train'])
    return available, _sealed(stem)

def _write_sample(root, row, rgb, mask, valid, label, region, *, sample_id=None):
    checked = sample_id is None
    sample_id = digest([row['identity'], label, region]) if checked else sample_id
    prefix = root/'samples'/sample_id
    prefix.mkdir(parents=True, exist_ok=not checked)
    image_path = prefix/'image.png'
    mask_path = prefix/'mask.npy'
    valid_path = prefix/'valid.npy'
    Image.fromarray(rgb).save(image_path)
    np.save(mask_path, mask, allow_pickle=False)
    np.save(valid_path, valid, allow_pickle=False)

    def member(path):
        result = dict(path=str(path.relative_to(root)))
        if checked:
            result['sha256'] = sha(path)
        return result

    origin = row['identity'] if checked else dict(task_id=row['task_id'], view_id=row['view_id'])
    exported = dict(id=sample_id, origin=origin, dataset=row['dataset'], category=row['category'],
                    task_id=row['task_id'], view_id=row['view_id'], lineage=row['lineage'], region=region,
                    source='predicted_visual_memory', label=label,
                    image=member(image_path), mask=member(mask_path), valid=member(valid_path))
    for optional in ('object_id', 'source_image', 'image_sha256', 'pixel_sha256'):
        if row.get(optional) is not None:
            exported[optional] = row[optional]
    return exported

def _row_examples(store, row, *, checked=True):
    if not row['members']:
        return
    with Image.open(_asset_path(store, row['rgb'], checked=checked)) as image:
        rgb = np.array(image.convert('RGB'))
    if checked and pixel_hash(rgb) != row['pixel_sha256']:
        raise FrozenCodeChanged('Visual-memory pixels no longer match their sealed origin')
    height, width = rgb.shape[:2]
    anomaly = row['anomaly']
    mask = np.zeros((height, width), dtype=bool)
    valid = np.ones_like(mask)
    if anomaly is not None:
        if 'anomaly' not in row['members'] or row['judgment'] != 'anomalous':
            raise FrozenCodeChanged('Anomaly-memory membership changed')
        scores = np.load(_asset_path(store, anomaly['map'], checked=checked), allow_pickle=False)
        valid = np.load(_asset_path(store, anomaly['valid'], checked=checked), allow_pickle=False)
        if scores.shape != mask.shape or valid.shape != mask.shape or valid.dtype != bool or not np.isfinite(scores).all():
            raise FrozenCodeChanged('Invalid anomaly-map supervision geometry')
        threshold = resolve_mask_threshold(row['policy']['anomaly_mask_threshold'], anomaly.get('family'))
        mask = (scores >= threshold) & valid
        if checked and int(mask.sum()) != anomaly['predicted_anomaly_pixels']:
            raise FrozenCodeChanged('Predicted anomaly mask changed')
        if mask.any():
            yield rgb, mask, valid, 1, [0, 0, width, height]
    for box in row['normal_regions']:
        if 'normal' not in row['members']:
            raise FrozenCodeChanged('Normal-memory membership changed')
        x0, y0, x1, y1 = box
        if not 0 <= x0 < x1 <= width or not 0 <= y0 < y1 <= height:
            raise FrozenCodeChanged('Normal-memory crop escaped the original frame')
        view = np.s_[y0:y1, x0:x1]
        if mask[view].any() or not valid[view].all():
            raise FrozenCodeChanged('Normal-memory crop overlaps predicted anomaly or invalid pixels')
        yield rgb[view], mask[view], valid[view], 0, box

def _sample_key(row, label, region, *, checked):
    rgb = row['pixel_sha256'] if checked else row['rgb']['path']
    if label == 0:
        return rgb, label, tuple(region)
    anomaly = row['anomaly']
    field = 'sha256' if checked else 'path'
    threshold = resolve_mask_threshold(row['policy']['anomaly_mask_threshold'], anomaly.get('family'))
    return rgb, label, anomaly['map'][field], anomaly['valid'][field], threshold

def _export_rows(store, root, rows):
    examples = []
    seen = set()
    for row in rows:
        for rgb, mask, valid, label, region in _row_examples(store, row):
            key = _sample_key(row, label, region, checked=True)
            if key not in seen:
                examples.append(_write_sample(root, row, rgb, mask, valid, label, region))
                seen.add(key)
    return examples

def export_snapshot(store_path, output_path, revision=None):
    store = Path(store_path).resolve()
    output = Path(output_path).resolve()
    if output == store or output.is_relative_to(store):
        raise ValueError('Adaptation export must use a separate directory')
    if output.exists():
        raise FileExistsError(output)
    rows, memory = _memory_records(store, revision)
    if not rows:
        raise ValueError('The snapshot has no authorized adaptation_source training memory')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.visual-memory-', dir=output.parent) as tmp:
        staging = Path(tmp)/'snapshot'
        staging.mkdir()
        examples = _export_rows(store, staging, rows)
        if {example['label'] for example in examples} != {0, 1}:
            raise ValueError('Adaptation requires valid examples from both visual memories')
        result = _sealed(dict(protocol=SNAPSHOT_PROTOCOL, memory=memory,
                              authority='predictions_only_train_scope', rows=examples))
        write_json(staging/'snapshot.json', result)
        os.rename(staging, output)
    return result

def _training_rows(snapshot, *, checked=True):
    value = read_json(snapshot/'snapshot.json')
    if checked:
        value = _verify(value, SNAPSHOT_PROTOCOL)
    elif value.get('protocol') != EXPERIMENT_SNAPSHOT:
        raise ValueError('VFM experiment training requires a snapshot from a registered VFM export')
    if value.get('authority') != 'predictions_only_train_scope':
        raise ValueError('Adaptation input authority changed')
    rows = value['rows']
    labels = {row['label'] for row in rows}
    if not labels or labels - {0, 1} or len({row['id'] for row in rows}) != len(rows):
        raise ValueError('Adaptation snapshots require distinct examples with binary prediction labels')
    if labels != {0, 1}:
        raise ValueError('Adaptation snapshots require distinct predicted normal and anomaly examples')
    for row in rows:
        if row['source'] != 'predicted_visual_memory' or not row['lineage']:
            raise ValueError('Adaptation accepts only prediction-derived visual-memory examples')
        for key in ('image', 'mask', 'valid'):
            _asset_path(snapshot, row[key], checked=checked)
    return value

def _plan_export(store, revision):
    rows, memory = _memory_records(store, revision, checked=False)
    if not rows:
        raise ValueError('The snapshot has no authorized adaptation_source training memory')
    seen = set()
    planned = []
    for row in rows:
        samples = []
        anomaly = row['anomaly']
        candidates = [(0, box) for box in row['normal_regions']]
        if anomaly is not None and anomaly['predicted_anomaly_pixels'] > 0:
            candidates.insert(0, (1, None))
        for label, region in candidates:
            key = _sample_key(row, label, region, checked=False)
            if key not in seen:
                samples.append([label, region])
                seen.add(key)
        planned.append(dict(row=row, samples=samples))
    return dict(memory=memory, rows=planned)

def _run_export(spec, output, progress):
    store = Path(spec['store']).resolve()
    snapshot = output/'pseudo_labels'
    if snapshot == store or snapshot.is_relative_to(store):
        raise ValueError('Adaptation export must use a separate directory')
    result_path = snapshot/'snapshot.json'
    if result_path.is_file():
        result = read_json(result_path)
        return dict(status='complete', snapshot=str(result_path), examples=len(result['rows']))
    progress.check_pause()
    plan_path = output/'export_plan.json'
    if plan_path.is_file():
        plan = read_json(plan_path)
    else:
        plan = _plan_export(store, spec.get('revision'))
        write_json(plan_path, plan)
    store = Path(plan['memory']['store'])
    rows = plan['rows']
    cursor = progress.state.get('next_task', 0)
    receipts = [snapshot/'rows'/f'{index:08}.json' for index in range(len(rows))]
    progress.update(phase='export', next_task=cursor, completed=cursor, total=len(rows))
    for index in range(cursor, len(rows)):
        progress.check_pause()
        receipt = receipts[index]
        if not receipt.is_file():
            item = rows[index]
            row = item['row']
            examples = []
            if item['samples']:
                for rgb, mask, valid, label, region in _row_examples(store, row, checked=False):
                    if [label, region if label == 0 else None] not in item['samples']:
                        continue
                    sample_id = f'{index:08}-{len(examples):04}'
                    examples.append(_write_sample(snapshot, row, rgb, mask, valid, label, region,
                                                  sample_id=sample_id))
            write_json(receipt, examples)
        progress.update(next_task=index + 1, completed=index + 1)
    progress.check_pause()
    examples = [example for receipt in receipts for example in read_json(receipt)]
    if {example['label'] for example in examples} != {0, 1}:
        raise ValueError('Adaptation requires valid examples from both visual memories')
    write_json(result_path, dict(protocol=EXPERIMENT_SNAPSHOT, memory=plan['memory'],
                                 authority='predictions_only_train_scope', rows=examples))
    return dict(status='complete', snapshot=str(result_path), examples=len(examples))

def _batch(snapshot, rows):
    from harnessad.models.vfm_backend import IMAGE_SIZE
    import torch

    size = (IMAGE_SIZE, IMAGE_SIZE)
    images, labels, masks, valid = [], [], [], []
    for row in rows:
        with Image.open(snapshot/row['image']['path']) as image:
            image = image.convert('RGB').resize(size, Image.Resampling.BILINEAR)
            images.append(np.array(image))
        labels.append(row['label'])
        for key, target in (('mask', masks), ('valid', valid)):
            pixels = np.load(snapshot/row[key]['path'], allow_pickle=False)
            resized = Image.fromarray(pixels.astype('uint8')).resize(size, Image.Resampling.NEAREST)
            target.append(np.array(resized))
    return (
        torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float().div_(255),
        torch.tensor(labels, dtype=torch.float32),
        torch.from_numpy(np.stack(masks))[:, None].float(),
        torch.from_numpy(np.stack(valid))[:, None].float(),
    )

def _loss(model, tensors):
    from torch.nn import functional as F
    from torchvision.ops import sigmoid_focal_loss

    images, labels, mask, valid = tensors
    score, logits, confidence = model(images)
    shape = logits.shape[-2:]
    mask = F.interpolate(mask, shape, mode='nearest')
    valid = F.interpolate(valid, shape, mode='nearest')
    image_loss = sigmoid_focal_loss(score.float(), labels, reduction='mean')
    logits = logits.float()
    pixel_loss = 5 * sigmoid_focal_loss(logits, mask, reduction='none')
    pixel_loss += (logits.sigmoid().clamp(0.1, 0.9) - mask).abs()
    weight = 1 + confidence.float().exp()
    pixel_loss = weight * pixel_loss - 0.1 * weight.log()
    return image_loss + (pixel_loss * valid).sum() / valid.sum().clamp_min(1)

def _torch_save(path, value):
    import torch

    fd, tmp = tempfile.mkstemp(prefix='.vfm-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            torch.save(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
        descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        Path(tmp).unlink(missing_ok=True)

def _optimize(snapshot, rows, asset, recipe, checkpoint, weights_file, resume, *, request=None, progress=None):
    import torch
    from harnessad.models.vfm_backend import WEIGHT_FIELDS, load_model

    device = torch.device(recipe['device'])
    torch.manual_seed(recipe['seed'])
    rng = torch.Generator().manual_seed(recipe['seed'])
    model = load_model(asset).to(device).train()
    model.backbone.eval()
    tunable = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
    buffers = {
        f'{prefix}.{name}' if prefix else name: value
        for prefix, module in model.named_modules() if module.training
        for name, value in module.named_buffers(recurse=False)
    }
    optimizer = torch.optim.AdamW(tunable.values(), lr=recipe['learning_rate'])
    start = 0
    if resume:
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if request is not None and (saved['request'] != request or saved['parameters'].keys() != tunable.keys()):
            raise FrozenCodeChanged('Adaptation resume checkpoint binding changed')
        with torch.no_grad():
            for name, value in saved['parameters'].items():
                tunable[name].copy_(value)
            for name, value in saved.get('buffers', {}).items():
                buffers[name].copy_(value)
        optimizer.load_state_dict(saved['optimizer'])
        rng.set_state(saved['generator'])
        torch.random.set_rng_state(saved['rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state(saved['cuda_rng'], device)
        start = saved['step']
    if progress is not None:
        progress.update(phase='optimizing', next_task=start, completed=start, total=recipe['steps'])
    batch_size = recipe['batch_size']
    for step in range(start, recipe['steps']):
        if progress is not None:
            progress.check_pause()
        indices = torch.randint(len(rows), (batch_size,), generator=rng).tolist()
        tensors = [item.to(device) for item in _batch(snapshot, [rows[i] for i in indices])]
        optimizer.zero_grad(set_to_none=True)
        loss = _loss(model, tensors)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('Non-finite AnomalyVFM adaptation loss')
        loss.backward()
        optimizer.step()
        state = dict(
            step=step + 1,
            parameters={name: parameter.detach().cpu() for name, parameter in tunable.items()},
            buffers={name: value.detach().cpu() for name, value in buffers.items()},
            optimizer=optimizer.state_dict(),
            generator=rng.get_state(),
            rng=torch.random.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None,
        )
        if request is not None:
            state['request'] = request
        _torch_save(checkpoint, state)
        if progress is not None:
            progress.update(next_task=step + 1, completed=step + 1)

    if progress is not None:
        progress.check_pause()
    _torch_save(weights_file, {
        name: {key: value.detach().cpu() for key, value in getattr(model, component).state_dict().items()}
        for component, name in WEIGHT_FIELDS.items()
    })

def _collect_exposure(rows, *, prior=None):
    lineage = set(prior.get('lineage', [])) if prior else set()
    tasks = set(prior.get('tasks', [])) if prior else set()
    objects = set(prior.get('objects', [])) if prior else set()
    paths = set(prior.get('paths', [])) if prior else set()
    hashes = set(prior.get('hashes', [])) if prior else set()
    for row in rows:
        aliases = source_aliases(row.get('dataset', '')) or frozenset({str(row.get('dataset', '')).strip().casefold()})
        for token in row.get('lineage', []):
            if isinstance(token, str) and token:
                lineage.add(token)
                if token.startswith('object:'):
                    raw_obj = token.split(':', 1)[1]
                    for alias in aliases:
                        objects.add(f'{alias}:{raw_obj}')
                elif token.startswith('task:'):
                    raw_task = token.split(':', 1)[1]
                    for alias in aliases:
                        tasks.add(f'{alias}:{raw_task}')
                elif token.startswith(('file:', 'pixels:')):
                    hashes.add(token.split(':', 1)[1])
        for field in ('task_id', 'view_id', 'id'):
            ident = row.get(field)
            if isinstance(ident, str) and ident:
                for alias in aliases:
                    tasks.add(f'{alias}:{ident}')
        obj_id = row.get('object_id')
        if isinstance(obj_id, str) and obj_id:
            for alias in aliases:
                objects.add(f'{alias}:{obj_id}')
        src_img = row.get('source_image')
        if isinstance(src_img, str) and src_img:
            paths.add(os.path.realpath(src_img))
        for hfield in ('image_sha256', 'pixel_sha256'):
            hval = row.get(hfield)
            if isinstance(hval, str) and hval:
                hashes.add(hval)
    return dict(
        protocol=ADAPTATION_EXPOSURE_PROTOCOL,
        lineage=sorted(lineage),
        tasks=sorted(tasks),
        objects=sorted(objects),
        paths=sorted(paths),
        hashes=sorted(hashes),
    )

def _load_prior_self_adaptation(prior, *, checked):
    if prior is None:
        return None, [], set(), 0
    if (not isinstance(prior, dict)
            or prior.get('protocol') != SELF_ADAPTATION_PROTOCOL
            or prior.get('authority') != 'prediction_pseudo_labels'
            or prior.get('ground_truth_used') is not False
            or not isinstance(prior.get('training_sources'), list)
            or not prior['training_sources']
            or not isinstance(prior.get('exposure_manifest'), str)):
        raise ValueError('Base AnomalyVFM asset has an invalid or incomplete self_adaptation provenance')
    exposure_file = Path(prior['exposure_manifest'])
    if not exposure_file.is_file():
        raise ValueError(f'Missing prior VFM adaptation exposure manifest: {exposure_file}')
    if checked and prior.get('exposure_sha256') is not None:
        verify_file(exposure_file, prior['exposure_sha256'])
    prior_exposure = read_json(exposure_file)
    if not isinstance(prior_exposure, dict) or prior_exposure.get('protocol') != ADAPTATION_EXPOSURE_PROTOCOL:
        raise ValueError('Invalid prior VFM adaptation exposure manifest')
    prior_history = prior.get('history')
    if not isinstance(prior_history, list) or not prior_history:
        prior_history = [dict(
            training_sources=list(prior['training_sources']),
            steps=prior['steps'],
            snapshot=prior.get('snapshot'),
            base_asset=prior.get('base_asset'),
        )]
    prior_total = sum(int(entry['steps']) for entry in prior_history)
    return prior_exposure, list(prior_history), set(prior['training_sources']), prior_total

def _write_adapted_asset(base_asset, weights_file, output, *, rows, training_sources, steps, snapshot_ref,
                         base_asset_ref=None, weights_sha256=None, selection_rows=()):
    checked = weights_sha256 is not None
    adapted = dict(base_asset)
    weights_abs = str(weights_file.resolve())
    old_checkpoint = adapted.get('checkpoint')
    adapted['checkpoint'] = weights_abs
    provenance = dict(adapted.get('provenance') or {})
    prior = provenance.get('self_adaptation')
    prior_exposure, prior_history, prior_sources, prior_total = _load_prior_self_adaptation(prior, checked=checked)
    exposure = _collect_exposure(rows, prior=prior_exposure)
    prior_selection = (prior_exposure or {}).get('selection')
    if selection_rows or prior_selection:
        from harnessad.core.isolation import keys

        selection = [dict(row, dataset=row['source'], source_image=row['image'],
                          lineage=[*row.get('host_lineage', []), *(f'{kind}:{value}' for kind, value in keys(row))])
                     for row in selection_rows]
        exposure['selection'] = _collect_exposure(selection, prior=prior_selection)
    exposure_path = output / 'adaptation_exposure.json'
    write_json(exposure_path, exposure)
    exposure_abs = str(exposure_path.resolve())
    exposure_sha = sha(exposure_path) if checked else None
    if checked and isinstance(adapted.get('files'), dict):
        old_exposure = prior.get('exposure_manifest') if isinstance(prior, dict) else None
        files = {key: value for key, value in adapted['files'].items()
                 if key not in (old_checkpoint, old_exposure)}
        files[weights_abs] = weights_sha256
        files[exposure_abs] = exposure_sha
        adapted['files'] = files
    elif not checked:
        adapted.pop('files', None)
    round_sources = sorted(set(training_sources))
    cumulative_sources = sorted(prior_sources | set(round_sources))
    round_entry = dict(
        round=len(prior_history) + 1,
        training_sources=round_sources,
        steps=steps,
        snapshot=snapshot_ref,
    )
    if base_asset_ref is not None:
        round_entry['base_asset'] = base_asset_ref
    history = [*prior_history, round_entry]
    self_adaptation = dict(
        protocol=SELF_ADAPTATION_PROTOCOL,
        authority='prediction_pseudo_labels',
        ground_truth_used=False,
        training_sources=cumulative_sources,
        steps=steps,
        total_steps=prior_total + steps,
        snapshot=snapshot_ref,
        exposure_manifest=exposure_abs,
        history=history,
    )
    if exposure_sha is not None:
        self_adaptation['exposure_sha256'] = exposure_sha
    if base_asset_ref is not None:
        self_adaptation['base_asset'] = base_asset_ref
    if 'selection' in exposure:
        self_adaptation['selection_ground_truth_used'] = True
    provenance['self_adaptation'] = self_adaptation
    adapted['provenance'] = provenance
    adapted_path = output / 'adapted_asset.json'
    write_json(adapted_path, adapted)
    return adapted_path, cumulative_sources

def _train_locked(snapshot, spec, asset, recipe, output, resume):
    from harnessad.models.vfm_backend import verified_paths

    verified_paths(asset)
    base_digest = digest(asset)
    request = _sealed(dict(protocol=REQUEST_PROTOCOL, source=source_identity(), recipe=recipe,
                           snapshot=spec['identity'], asset=base_digest))
    request_path = output/'request.json'
    if request_path.exists() and read_json(request_path) != request:
        raise FrozenCodeChanged('Adaptation request binding changed')
    write_json(request_path, request)
    result_file = output/'result.json'
    weights_file = output/'model.pkl'
    adapted_file = output/'adapted_asset.json'
    if result_file.exists():
        result = _verify(read_json(result_file), REQUEST_PROTOCOL)
        if result['request'] != request['identity']:
            raise FrozenCodeChanged('Completed adaptation receipt is outside its request')
        verify_file(weights_file, result['weights']['sha256'])
        if 'adapted_asset' in result:
            verify_file(adapted_file, result['adapted_asset']['sha256'])
        return result
    checkpoint = output/'latest.pt'
    if checkpoint.exists() and not resume:
        raise ValueError('An interrupted adaptation requires explicit --resume')
    if resume and not checkpoint.exists():
        raise ValueError('The adaptation has no committed optimizer step to resume')
    rows = spec['rows']
    _optimize(snapshot, rows, asset, recipe, checkpoint, weights_file, resume, request=request['identity'])
    round_sources = sorted({row['dataset'] for row in rows})
    weights_sha = sha(weights_file)
    adapted_path, cumulative_sources = _write_adapted_asset(
        asset, weights_file, output,
        rows=rows, training_sources=round_sources, steps=recipe['steps'],
        snapshot_ref=spec['identity'], base_asset_ref=base_digest, weights_sha256=weights_sha,
    )
    result = _sealed(dict(
        protocol=REQUEST_PROTOCOL, status='complete', request=request['identity'],
        snapshot=spec['identity'], asset=base_digest, training_sources=cumulative_sources,
        round_training_sources=round_sources,
        steps=recipe['steps'], authority='prediction_pseudo_labels',
        weights=dict(path='model.pkl', sha256=weights_sha),
        adapted_asset=dict(path=adapted_path.name, sha256=sha(adapted_path)),
    ))
    write_json(result_file, result)
    return result

def _recipe(steps, batch_size=4, learning_rate=1e-4, device='cpu', seed=42):
    if (any(type(item) is not int for item in (steps, batch_size, seed))
            or min(steps, batch_size) <= 0 or seed < 0 or type(learning_rate) not in (int, float)
            or not math.isfinite(learning_rate) or learning_rate <= 0):
        raise ValueError('Invalid adaptation recipe')
    if not isinstance(device, str) or (device != 'cpu' and not (device.startswith('cuda:') and device[5:].isdigit())):
        raise ValueError('Specify cpu or an explicit cuda:N device')
    return dict(steps=steps, batch_size=batch_size, learning_rate=learning_rate, device=device, seed=seed)

def _run_train(spec, output, progress, *, online=False, selection_rows=()):
    result_path = output/'result.json'
    if result_path.is_file():
        return read_json(result_path)
    progress.check_pause()
    plan_path = output/'train_plan.json'
    if plan_path.is_file():
        plan = read_json(plan_path)
    else:
        snapshot = Path(spec['snapshot']).resolve()
        if snapshot.name == 'snapshot.json':
            snapshot = snapshot.parent
        if output == snapshot or output.is_relative_to(snapshot):
            raise ValueError('Adaptation output must use a separate directory')
        recipe_keys = ('steps', 'batch_size', 'learning_rate', 'device', 'seed')
        recipe = _recipe(**{key: spec[key] for key in recipe_keys if key in spec})
        plan = dict(snapshot=str(snapshot), asset_file=spec['asset'], asset=read_json(spec['asset']),
                    recipe=recipe, rows=_training_rows(snapshot, checked=False, online=online)['rows'])
        write_json(plan_path, plan)
    snapshot = Path(plan['snapshot'])
    recipe, rows = plan['recipe'], plan['rows']
    checkpoint = output/'latest.pt'
    weights = output/'model.pkl'
    _optimize(snapshot, rows, plan['asset'], recipe, checkpoint, weights, checkpoint.is_file(), progress=progress)
    round_sources = sorted({row['dataset'] for row in rows})
    snapshot_file = str(snapshot/'snapshot.json')
    adapted_path, cumulative_sources = _write_adapted_asset(
        plan['asset'], weights, output,
        rows=rows, training_sources=round_sources, steps=recipe['steps'],
        snapshot_ref=snapshot_file, base_asset_ref=str(plan['asset_file']),
        selection_rows=selection_rows,
    )
    result = dict(status='complete', snapshot=snapshot_file, asset=plan['asset_file'],
                  steps=recipe['steps'], training_sources=cumulative_sources,
                  round_training_sources=round_sources,
                  authority='prediction_pseudo_labels', weights=dict(path=weights.name),
                  adapted_asset=str(adapted_path.resolve()))
    write_json(result_path, result)
    return result

def run_experiment(workflow, spec, output, progress):
    if workflow == 'vfm-export':
        return _run_export(spec, Path(output), progress)
    if workflow == 'vfm-train':
        return _run_train(spec, Path(output), progress)
    raise ValueError(f'Unsupported VFM experiment workflow {workflow!r}')

def train(snapshot_dir, asset_path, output_dir, *, steps, batch_size=4, learning_rate=1e-4,
          device='cpu', seed=42, resume=False):
    snapshot = Path(snapshot_dir).resolve()
    output = Path(output_dir).resolve()
    if output == snapshot or output.is_relative_to(snapshot):
        raise ValueError('Adaptation output must use a separate directory')
    recipe = _recipe(steps, batch_size, learning_rate, device, seed)
    spec = _training_rows(snapshot)
    asset = read_json(asset_path)
    output.mkdir(parents=True, exist_ok=True)
    with (output/'adaptation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _train_locked(snapshot, spec, asset, recipe, output, resume)

def main(argv=None):
    parser = argparse.ArgumentParser(prog='harnessad vfm-adapt', description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    export = commands.add_parser('export', help='Export an authorized prediction-only memory snapshot')
    export.add_argument('--store', required=True)
    export.add_argument('--output', required=True)
    export.add_argument('--revision', type=int)
    adapt = commands.add_parser('train', help='Run an explicit offline AnomalyVFM adaptation job')
    adapt.add_argument('--snapshot', required=True)
    adapt.add_argument('--asset', required=True)
    adapt.add_argument('--output', required=True)
    adapt.add_argument('--steps', required=True, type=int)
    adapt.add_argument('--batch-size', type=int, default=4)
    adapt.add_argument('--learning-rate', type=float, default=1e-4)
    adapt.add_argument('--device', default='cpu')
    adapt.add_argument('--seed', type=int, default=42)
    adapt.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)
    if args.command == 'export':
        result = export_snapshot(args.store, args.output, args.revision)
        summary = dict(identity=result['identity'], examples=len(result['rows']))
    else:
        summary = train(args.snapshot, args.asset, args.output, steps=args.steps, batch_size=args.batch_size,
                        learning_rate=args.learning_rate, device=args.device, seed=args.seed, resume=args.resume)
    return summary
