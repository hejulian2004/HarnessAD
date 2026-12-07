import os
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter
from harnessad.core.common import digest, immutable_json, read_json, resolve, sha, write_json
from harnessad.core.managed_runtime import managed

SPLITS = {'train', 'development', 'acceptance', 'test'}
DATASET_GROUPS = (
    frozenset({'visa', 'visa_dr', 'visa-dr'}),
    frozenset({'mvtec', 'mvtec_ad', 'mvtec-ad'}),
    frozenset({'dtd', 'dtd_synthetic'}),
)

def source_aliases(source):
    if not isinstance(source, str) or not source.strip():
        return frozenset()
    normalized = source.strip().casefold()
    for group in DATASET_GROUPS:
        if normalized in group:
            return group
    return frozenset({normalized})

def same_source(left, right):
    return bool(source_aliases(left) & source_aliases(right))

def public_sample(row):
    fields={'id','image','source','category','object_id','split','sha256','pixel_sha256',
            'canonical_category','category_aliases','source_image_id','acquisition'}
    value={k:v for k,v in row.items() if k in fields}
    if row.get('views'):
        value['views']=[{k:v for k,v in view.items() if k in fields} for view in row['views']]
    from harnessad.core.isolation import fingerprints, keys
    value['host_lineage'] = sorted(f'{kind}:{key}' for kind, key in keys(row)) if managed() else sorted(fingerprints(row))
    return value

def category_keys(row):
    return {str(x).strip().casefold() for x in [row['category'], row.get('canonical_category', row['category'])]
            + row.get('category_aliases', [])}

def load_manifest(path, protocol='adaptation', targets=()):
    manifest_file = Path(path).resolve()
    manifest_dir = manifest_file.parent
    value = read_json(manifest_file)
    if value.get('version') != 1 or not isinstance(value.get('rows'), list):
        raise ValueError('Expected version=1 manifest with rows')
    identities, groups, pixels, checksums, realpaths = set(), {}, {}, {}, {}
    hashing = not managed()
    targets = {x.strip().casefold() for x in targets}
    if protocol == 'strict' and not targets:
        raise ValueError('Strict data protocol requires target categories')
    for row in value['rows']:
        for key in ('id', 'image', 'source', 'category', 'object_id', 'split') + (('sha256', 'pixel_sha256') if hashing else ()):
            if not row.get(key):
                raise ValueError(f'Missing manifest field: {key}')
        if row['id'] in identities or row['split'] not in SPLITS:
            raise ValueError('Duplicate sample identity or invalid split')
        identities.add(row['id'])
        for view in [row]+row.get('views',[]):
            for key in ('id','image') + (('sha256','pixel_sha256') if hashing else ()):
                if not view.get(key): raise ValueError('Missing multi-view image identity')
            object_id=view.get('object_id',row['object_id'])
            if object_id!=row['object_id']: raise ValueError('Views of an episode must share the same physical object')
            image_path = os.path.realpath((manifest_dir / Path(view['image']).expanduser()))
            for index, key in (
                (groups, object_id),
                (pixels, view.get('pixel_sha256')),
                (checksums, view.get('sha256')),
                (realpaths, image_path),
            ):
                if key is None:
                    continue
                if key in index and index[key] != row['split']:
                    raise ValueError('Physical object or identical pixels cross data splits')
                index[key] = row['split']
        if protocol == 'strict' and row['split'] != 'test' and category_keys(row) & targets:
            raise ValueError('Target category exposed to research data')
    from harnessad.core.isolation import components
    if any(len({r['split'] for r in group})>1 for group in components(value['rows'])):
        raise ValueError('Physical object aliases or derived images cross data splits')
    if not hashing:
        return dict(value, identity=str(manifest_file))
    actual = digest({k:v for k,v in value.items() if k != 'identity'})
    if value.get('identity', actual) != actual:
        raise ValueError('Manifest contents differ from their sealed identity')
    value['identity'] = actual
    return value

def validate_image(row):
    path = resolve(row['image'])
    with Image.open(path) as image:
        rgb = np.array(image.convert('RGB'))
    return rgb

def pixel_hash(rgb):
    import hashlib
    return hashlib.sha256(str(rgb.shape).encode() + rgb.tobytes()).hexdigest()

def prepare_manifest(rows, output, protocol='adaptation', targets=(), seed=42):
    rows = [dict(r) for r in rows]
    parents = {}
    def find(x):
        parents.setdefault(x, x)
        if parents[x] != x:
            parents[x] = find(parents[x])
        return parents[x]
    def union(a,b):
        a,b = find(a),find(b)
        parents[max(a,b)] = min(a,b)
    for row in rows:
        with Image.open(resolve(row['image'])) as image:
            rgb = np.array(image.convert('RGB'))
        row.update(sha256=sha(resolve(row['image'])), pixel_sha256=pixel_hash(rgb))
        row.setdefault('id', digest([row['image'], row['source']])[:24])
        union('object:' + row['object_id'], 'pixels:' + row['pixel_sha256'])
        if protocol == 'strict':
            union('object:' + row['object_id'], 'category:' + row.get('canonical_category', row['category']).casefold())
    from harnessad.core.isolation import components
    for group in components(rows):
        for row in group:union('object:'+group[0]['object_id'],'object:'+row['object_id'])
    assignment = {}
    targets = {x.casefold() for x in targets}
    for row in rows:
        group = find('object:' + row['object_id'])
        if row.get('split') == 'test':
            chosen = 'test'
        elif protocol == 'strict' and category_keys(row) & targets:
            raise ValueError('Remove target categories from source inventory before preparing strict research data')
        else:
            draw = int(digest([seed, group])[:8], 16) / 2**32
            chosen = 'train' if draw < .7 else 'development' if draw < .85 else 'acceptance'
        if group in assignment and assignment[group] != chosen:
            raise ValueError('Official test object overlaps research data')
        assignment[group] = chosen
        row['split'] = chosen
    value = dict(version=1, protocol=protocol, seed=seed, target_categories=sorted(targets), rows=rows)
    value['identity'] = digest(value)
    immutable_json(output, value)
    return load_manifest(output, protocol, targets)

def grow(mask, radius):
    if radius < 0 or radius > 1024:
        raise ValueError('Invalid boundary margin')
    if not radius:
        return mask.astype(bool)
    return np.array(Image.fromarray(mask.astype('uint8') * 255).filter(
                    ImageFilter.MaxFilter(radius * 2 + 1))) > 0

def source_view(row, view_id=None):
    if view_id is None or view_id == row['id']:
        return row
    view = next((v for v in row.get('views', []) if v['id'] == view_id), None)
    if view is None:
        raise ValueError('Unknown source view')
    result = {k: v for k, v in row.items() if k not in
              ('views', 'label', 'mask', 'mask_sha256', 'foreground', 'foreground_sha256')}
    for key in ('source', 'object_id', 'split'):
        if key in view and view[key] != row[key]:
            raise ValueError('View changes source authority')
    result.update(view)
    return result

def region_source(record, manifest):
    row = next((r for r in manifest['rows'] if r['id'] == record['sample_id']), None)
    if row is None:
        raise ValueError('Unknown region source')
    source = source_view(row, record.get('view_id'))
    for key, expected in (('source', source['source']), ('split', source['split']), ('object_id', source['object_id']),
                          ('category', source['category']), ('image_sha256', source['sha256']),
                          ('pixel_sha256', source['pixel_sha256'])):
        if record.get(key) != expected:
            raise ValueError('Region source identity mismatch: '+key)
    if resolve(record['image']) != resolve(source['image']):
        raise ValueError('Region source image path mismatch')
    return source

def harvest_views(episode_folder, manifest, output, track='agent', margin=8):
    identity = read_json(Path(episode_folder) / 'identity.json')
    row = next((r for r in manifest['rows'] if r['id'] == identity['sample_id']), None)
    if row is None:
        raise ValueError('Unknown training episode')
    return [harvest(episode_folder, manifest, output, track, margin, view['id'])
            for view in [row]+row.get('views', [])]

def harvest(episode_folder, manifest, output, track='agent', margin=8, view_id=None):
    from harnessad.core.store import Episode
    identity = read_json(Path(episode_folder) / 'identity.json')
    source = next((r for r in manifest['rows'] if r['id'] == identity['sample_id']), None)
    if not source or source['split'] != 'train':
        raise ValueError('Only matching authorized training episodes may produce data')
    parent = source
    views = [parent]+parent.get('views', [])
    source = source_view(parent, view_id)
    view_index = next(i for i, v in enumerate(views) if v['id'] == source['id'])
    rgb = validate_image(source)
    episode = Episode(episode_folder, identity, readonly=True)
    try:
        state = episode.state()
        if not state or state['status'] != 'complete':
            raise ValueError('Incomplete episode is not a training candidate')
        if len(state['roots']) != len(views):
            raise ValueError('Episode view coverage mismatch')
        root_id = state['roots'][view_index]
        proposals = [p for p in state.get('regions', []) if
                     episode.get(p['mask_id'],'mask')['root_id']==root_id]
        normal = np.zeros(rgb.shape[:2], bool)
        exclusion = np.zeros_like(normal)
        for item in proposals:
            pixels = episode.array(item['mask_id'], 'mask').astype(bool)
            if pixels.shape != normal.shape:
                raise ValueError('Harvest mask must use original coordinates')
            if item['role'] == 'normal':
                normal |= pixels
            else:
                exclusion |= pixels
        quality = None
        if track == 'annotation':
            if not source.get('mask') or not source.get('mask_sha256'):
                raise ValueError('Annotation track requires explicit training pixel annotation')
            with Image.open(resolve(source['mask'])) as image:
                truth = np.array(image.convert('L')) > 0
            if truth.shape != normal.shape:
                raise ValueError('Annotation shape mismatch')
            exclusion |= truth
            if not source.get('foreground') or not source.get('foreground_sha256'):
                raise ValueError('Annotation track requires an explicit valid foreground mask')
            with Image.open(resolve(source['foreground'])) as image:
                normal = np.array(image.convert('L')) > 0
            if normal.shape != truth.shape:
                raise ValueError('Foreground shape mismatch')
        elif track != 'agent':
            raise ValueError('Unknown collection track')
        usable = normal & ~grow(exclusion, margin)
        root = Path(output).resolve()
        root.mkdir(parents=True, exist_ok=True)
        key = digest([parent['id'], source['id'], track, identity, proposals, margin])[:24]
        mask_path = root / (key + '.npy')
        if mask_path.exists() and not np.array_equal(np.load(mask_path, allow_pickle=False), usable):
            raise ValueError('Harvest identity conflict')
        if not mask_path.exists(): np.save(mask_path, usable, allow_pickle=False)
        record = dict(version=1, id=key, sample_id=parent['id'], view_id=source['id'],
                      root_image_id=root_id, image=str(resolve(source['image'])),
                      image_sha256=source['sha256'], pixel_sha256=source['pixel_sha256'],
                      object_id=source['object_id'], category=source['category'], source=source['source'],
                      split='train', track=track, usable_mask=str(mask_path), mask_sha256=sha(mask_path),
                      accepted_pixels=int(usable.sum()), status='candidate' if usable.any() else 'rejected',
                      manifest_identity=manifest['identity'], episode=str(Path(episode_folder).resolve()),
                      episode_identity=digest(identity), margin=margin,
                      quality=quality, supervised_label='normal_region',
                      note='A candidate is not a verified normal image; no inpainting or black filling.')
        record['evidence'] = [dict(role=p['role'], mask_id=p['mask_id'],
                                  mask_sha256=episode.get(p['mask_id'], 'mask')['sha256'],
                                  evidence_ids=p.get('evidence_ids', []), reason=p.get('reason', ''))
                              for p in proposals]
        record['boxes'] = [p for p in proposals if 'box' in p]
        record['normal_crops'] = []
        for index,proposal in enumerate(record['boxes']):
            if proposal['role'] != 'normal': continue
            x1,y1,x2,y2 = proposal['box']
            if usable[y1:y2,x1:x2].all():
                crop = root/(key+f'_box{index}.png')
                if not crop.exists(): Image.fromarray(rgb[y1:y2,x1:x2]).save(crop)
                with Image.open(crop) as saved:
                    if not np.array_equal(np.array(saved.convert('RGB')), rgb[y1:y2,x1:x2]):
                        raise ValueError('Harvest crop identity conflict')
                record['normal_crops'].append(dict(image=str(crop),sha256=sha(crop),box=proposal['box'],
                       role='normal_candidate',parent_image_sha256=source['sha256']))
        immutable_json(root / (key + '.json'), record)
        return record
    finally:
        episode.close()

def audit_regions(records, manifest):
    contaminated, selected, total = 0, 0, 0
    details = []
    for item in records:
        row = region_source(item, manifest)
        if row['split'] != 'train':
            raise ValueError('Wrong source authority')
        validate_image(row)
        if row.get('mask'):
            pass
            with Image.open(resolve(row['mask'])) as image:
                truth = np.array(image.convert('L')) > 0
        elif row.get('label')==0:
            truth = np.zeros(validate_image(row).shape[:2],bool)
        else:
            raise ValueError('Quality evaluation requires checked annotations')
        pass
        usable = np.load(item['usable_mask'], allow_pickle=False).astype(bool)
        if usable.shape != truth.shape:
            raise ValueError('Candidate mask is not in annotation coordinates')
        bad = int((usable & truth).sum())
        count = int(usable.sum())
        contaminated += bad
        selected += count
        total += 1
        details.append(dict(id=item['id'], contaminated_pixels=bad, selected_pixels=count))
    return dict(manifest_identity=manifest['identity'], regions=total, selected_pixels=selected,
                contaminated_pixels=contaminated, contamination=contaminated / selected if selected else None,
                details=details, role='offline_quality_evaluation')
