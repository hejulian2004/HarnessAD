import argparse
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path

from harnessad.core.common import digest, immutable_json, read_json, resolve, sha, source_identity, write_json
from harnessad.core.data import (
    audit_regions, category_keys, harvest_views, load_manifest, public_sample, region_source,
    same_source, source_aliases, source_view, validate_image,
)

from harnessad.inspection.routing import require_family, validate_assets

from .normal_region_runtime.identity import MODE, SOURCE_FIELDS, checked, identified
from .normal_region_runtime.lineage import (
    audit_initialization, audit_initialization_lineage, eligible_records, lineage_components,
)

@contextmanager
def campaign_lock(folder):
    import fcntl
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / '.controller.lock').open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield folder
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)

def _receipt_path(folder, sample_id):
    return folder / 'receipts' / (digest(sample_id) + '.json')

def prepare_collection(config, manifest, output, sources=None):
    validate_assets(config.get('assets', {}))
    folder = Path(output).resolve()
    manifest = deepcopy(manifest)
    for row in manifest['rows']:
        ids = [v['id'] for v in [row]+row.get('views', [])]
        if len(ids) != len(set(ids)):
            raise ValueError('A collection task must have unique per-view IDs')
        for view in [row] + row.get('views', []):
            source_view(row, view['id'])
            for key in ('image', 'mask', 'foreground'):
                if view.get(key): view[key] = str(resolve(view[key]))
    manifest = identified({k: v for k, v in manifest.items() if k != 'identity'})
    sources = sorted(set(sources if sources is not None else (r['source'] for r in manifest['rows'])))
    if len(sources) < 2:
        raise ValueError('LOSO collection requires at least two declared datasets')
    rows = [r for r in manifest['rows'] if r['split'] == 'train' and r['source'] in sources]
    members = {source: sorted(r['id'] for r in rows if r['source'] == source) for source in sources}
    if any(not ids for ids in members.values()):
        raise ValueError('Every declared dataset needs explicit training collection members')
    folder.mkdir(parents=True, exist_ok=True)
    immutable_json(folder / 'manifest.json', manifest)
    load_manifest(folder / 'manifest.json')
    cfg = deepcopy(config)
    cfg['policy_dir'] = str(resolve(cfg['policy_dir']))
    cfg['budget']['ledger'] = str(folder / 'collection_budget.json')
    cfg['training']['isolation_mode'] = MODE
    immutable_json(folder / 'config.json', cfg)
    from harnessad.inspection.runtime import policy_identity
    request = identified(dict(version=1, mode=MODE, manifest_identity=manifest['identity'],
                              config_identity=digest(cfg), code_identity=source_identity(),
                              policy_identity=policy_identity(resolve(cfg['policy_dir'])),
                              sources=sources, members=members, track='agent',
                              margin=cfg['boundary_pixels']))
    immutable_json(folder / 'request.json', request)
    return dict(status='prepared', sources=sources, samples=len(rows), request_identity=request['identity'])

def read_campaign(folder):
    folder = Path(folder).resolve()
    request = checked(read_json(folder / 'request.json'))
    if request.get('mode') != MODE:
        raise ValueError('Not a normal-region LOSO campaign')
    manifest = load_manifest(folder / 'manifest.json')
    config = read_json(folder / 'config.json')
    validate_assets(config.get('assets', {}))
    pass
    if False:
        from harnessad.core.common import FrozenCodeChanged
        raise FrozenCodeChanged('Collection code changed; prepare a new campaign')
    from harnessad.inspection.runtime import policy_identity
    pass
    actual = {s: sorted(r['id'] for r in manifest['rows'] if r['split'] == 'train' and r['source'] == s)
              for s in request['sources']}
    if actual != request['members'] or any(not ids for ids in actual.values()):
        raise ValueError('Collection scope changed')
    return folder, request, manifest, config

def collect_all(folder, client=None):
    from harnessad.inspection.runtime import inspect
    with campaign_lock(folder):
        folder, request, manifest, config = read_campaign(folder)
        if (folder / 'collection_seal.json').exists():
            return freeze_collection(folder)
        by_id = {r['id']: r for r in manifest['rows']}
        for source, ids in request['members'].items():
            for sample_id in ids:
                receipt_path = _receipt_path(folder, sample_id)
                if receipt_path.exists():
                    _read_receipt(folder, request, by_id[sample_id])
                    continue
                episode = folder / 'episodes' / digest(sample_id)
                write_json(folder / 'status.json', dict(status='collecting', source=source, sample_id=sample_id))
                try:
                    result = inspect(config, public_sample(by_id[sample_id]), episode,
                                     manifest['identity'], client=client, collection=True)
                    if result['status'] != 'complete':
                        raise ValueError('Collection task incomplete; global training barrier remains closed')
                    records = harvest_views(episode, manifest, folder / 'regions', margin=request['margin'])
                    paths = {str(folder / 'regions' / (r['id'] + '.json')):
                             sha(folder / 'regions' / (r['id'] + '.json')) for r in records}
                    receipt = identified(dict(sample_id=sample_id, source=source,
                        request_identity=request['identity'], episode=str(episode),
                        episode_identity=digest(read_json(episode / 'identity.json')),
                        episode_database_sha256=sha(episode / 'episode.json'),
                        result_sha256=sha(episode / 'result.json'), regions=paths))
                    immutable_json(receipt_path, receipt)
                except Exception as exc:
                    write_json(folder / 'status.json', dict(status='collection_failed', source=source,
                        sample_id=sample_id, error=type(exc).__name__, message=str(exc)))
                    raise
        return freeze_collection(folder)

def _read_receipt(folder, request, row):
    from harnessad.core.store import Episode
    path = _receipt_path(folder, row['id'])
    if not path.exists():
        raise ValueError('Global collection incomplete: '+row['source']+'/'+row['id'])
    receipt = checked(read_json(path))
    if (receipt['sample_id'] != row['id'] or receipt['source'] != row['source']):
        raise ValueError('Collection receipt source mismatch')
    episode_path = Path(receipt['episode'])
    pass
    identity = read_json(episode_path / 'identity.json')
    if (identity.get('collection') is not True):
        raise ValueError('Collection episode identity mismatch')
    pass
    pass
    if read_json(episode_path / 'result.json')['status'] != 'complete':
        raise ValueError('Collection result is incomplete')
    episode = Episode(episode_path, identity, readonly=True)
    try:
        state = episode.state()
        if not state or state['status'] != 'complete':
            raise ValueError('Collection episode incomplete')
    finally:
        episode.close()
    records = []
    for filename, checksum in receipt['regions'].items():
        path = Path(filename)
        if path.parent != folder / 'regions':
            raise ValueError('Collected region changed')
        record = read_json(path)
        if record['sample_id'] != row['id']:
            raise ValueError('Collected region belongs to another episode')
        records.append(record)
    expected = Counter(v['id'] for v in [row] + row.get('views', []))
    if Counter(r['view_id'] for r in records) != expected:
        raise ValueError('Incomplete per-view collection coverage')
    return receipt, records

def freeze_collection(folder):
    folder, request, manifest, _ = read_campaign(folder)
    by_id = {r['id']: r for r in manifest['rows']}
    receipts, accepted, quarantine, seen = {}, [], [], set()
    coverage = {}
    for source, ids in request['members'].items():
        coverage[source] = dict(samples=len(ids), completed=0, views=0)
        for sample_id in ids:
            receipt, records = _read_receipt(folder, request, by_id[sample_id])
            receipts[sample_id] = receipt['identity']
            coverage[source]['completed'] += 1
            coverage[source]['views'] += len(records)
            for record in records:
                row = region_source(record, manifest)
                validate_image(row)
                pass
                if record['status'] != 'candidate':
                    quarantine.append(dict(id=record['id'], reason='no_positive_normal_region'))
                    continue
                if not row.get('mask') and row.get('label') != 0:
                    quarantine.append(dict(id=record['id'], reason='missing_pixel_quality_authority'))
                    continue
                quality = audit_regions([record], manifest)
                if quality['contamination'] is None or quality['contamination'] > .005:
                    quarantine.append(dict(id=record['id'], reason='anomaly_contamination', quality=quality))
                    continue
                key = (record['pixel_sha256'], record['mask_sha256'])
                if key in seen:
                    quarantine.append(dict(id=record['id'], reason='duplicate_region'))
                    continue
                seen.add(key)
                accepted.append(record)
    seal = identified(dict(version=1, mode=MODE, request_identity=request['identity'],
                           manifest_identity=manifest['identity'], receipts=receipts,
                           coverage=coverage, records=accepted, quarantine=quarantine))
    immutable_json(folder / 'collection_seal.json', seal)
    write_json(folder / 'status.json', dict(status='collection_complete', seal_identity=seal['identity'],
                                          coverage=coverage))
    return seal

def validate_training_fold(fold, records, asset):
    require_family(asset.get('family'))
    checked(fold)
    if fold.get('mode') != MODE:
        raise ValueError('Invalid training isolation mode')
    folder, request, manifest, _ = read_campaign(fold['campaign'])
    seal = freeze_collection(folder)
    pass
    target = fold['excluded_source']
    if target not in request['sources'] or fold['allowed_sources'] != sorted(set(request['sources'])-{target}):
        raise ValueError('Invalid fold source exclusion')
    expected, exclusions = eligible_records(seal, manifest, target, fold.get('category'))
    if records != expected or fold['record_ids'] != [r['id'] for r in expected] or fold['excluded_records'] != exclusions:
        raise ValueError('Training records violate target/duplicate/view lineage isolation')
    if not records:
        raise ValueError('No eligible source-only normal regions')
    pass
    audit_initialization(asset, fold['allowed_sources'])
    audit_initialization_lineage(asset, manifest, target)
    if asset['family'] == 'anomalydino':
        if not fold.get('category') or any(fold['category'].casefold() not in category_keys(region_source(r, manifest))
                                           for r in records):
            raise ValueError('AnomalyDINO requires legal category-matched references')
    return manifest

def prepare_fold(campaign, target, model_id, output, category=None):
    from harnessad.models.training import train_detector
    folder, request, manifest, config = read_campaign(campaign)
    seal = freeze_collection(folder)
    if target not in request['sources'] or model_id not in config['assets']:
        raise ValueError('Unknown target dataset or initialization asset')
    asset = config['assets'][model_id]
    records, exclusions = eligible_records(seal, manifest, target, category)
    output = Path(output).resolve()
    if asset['family'] == 'anomalydino' and not category:
        raise ValueError('Select an explicit target category for AnomalyDINO')
    elif not records:
        reason = 'No legal category-matched references' if asset['family'] == 'anomalydino' else 'No eligible source-only regions'
    else:
        reason = None
    if reason:
        result = dict(status='unavailable', excluded_source=target, model_id=model_id, category=category,
                      reason=reason, output=str(output))
        immutable_json(output / 'unavailable.json', result)
        return result
    fold = identified(dict(version=1, mode=MODE, campaign=str(folder), excluded_source=target,
        allowed_sources=sorted(set(request['sources'])-{target}), category=category,
        collection_seal_identity=seal['identity'], initialization_identity=digest(asset),
        record_ids=[r['id'] for r in records], excluded_records=exclusions))
    validate_training_fold(fold, records, asset)
    job = train_detector(config, manifest, records, model_id, output, isolation=fold)
    immutable_json(output / 'fold.json', fold)
    return dict(job, excluded_source=target, category=category, output=str(output))

def prepare_all_folds(campaign, model_ids, output):
    folder, request, manifest, config = read_campaign(campaign)
    freeze_collection(folder)
    jobs = []
    for target in request['sources']:
        for model_id in model_ids:
            if model_id not in config['assets']: raise ValueError('Unknown initialization asset')
            asset = config['assets'][model_id]
            categories = [None]
            if asset['family'] == 'anomalydino':
                categories = sorted({r.get('canonical_category', r['category']) for r in manifest['rows']
                                     if r['source'] == target})
                if asset.get('category'):
                    categories = [c for c in categories if c.casefold() == asset['category'].casefold()]
                    if not categories: categories = [asset['category']]
            for category in categories:
                path = Path(output).resolve() / digest([target, model_id, category])[:24]
                jobs.append(prepare_fold(folder, target, model_id, path, category))
    result = dict(status='prepared', campaign=str(folder), jobs=jobs, training_started=False)
    immutable_json(Path(output) / 'jobs.json', result)
    return result

def inference_isolation_error(asset, isolation, source):
    try:require_family(asset.get('family'))
    except ValueError as exc:return str(exc)
    p = asset.get('provenance', {})
    required = isolation.get('mode') == 'loso' or p.get('training_protocol') == MODE
    if not required: return None
    target = p.get('excluded_source')
    if p.get('training_protocol') != MODE or not same_source(source, target):
        return 'LOSO model exclusion source mismatch; no fallback allowed'
    target_aliases = source_aliases(target)
    if (not same_source(isolation.get('excluded_source', target), target)
            or {source_aliases(item) for item in asset.get('allowed_sources', [])} != {target_aliases}):
        return 'LOSO model routing authority mismatch'
    allowed = p.get('allowed_training_sources')
    if not isinstance(allowed, list) or not allowed:
        return 'LOSO model training sources are invalid'
    allowed_aliases = {source_aliases(item) for item in allowed}
    if target_aliases in allowed_aliases or frozenset() in allowed_aliases:
        return 'LOSO model training sources are invalid'
    for field in SOURCE_FIELDS:
        values = p.get(field)
        if not isinstance(values, list) or {source_aliases(item) for item in values} - allowed_aliases:
            return 'LOSO model exposes target/unknown training, selection or reference sources'
    if p.get('target_labels_used_for_checkpoint_selection') is not False:
        return 'LOSO model selected using target labels or unknown authority'
    if not all(p.get(k) for k in ('training_fold_identity', 'collection_seal_identity', 'initialization_identity')):
        return 'LOSO model is missing fold/collection/initialization provenance'
    return None

def validate_inference_request(asset, request):
    require_family(asset.get('family'))
    if 'training_verification' in request:
        from harnessad.models.training_validation import authorize_inference
        authorize_inference(asset,request)
        return
    if 'verification_device' in request:raise ValueError('Device override requires a sealed training verification grant')
    error = inference_isolation_error(asset, request.get('dataset_isolation', {}), request.get('source'))
    if error: raise ValueError(error)
