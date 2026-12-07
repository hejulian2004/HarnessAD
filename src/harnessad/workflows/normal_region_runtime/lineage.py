from harnessad.core.common import digest, read_json, resolve, sha

from harnessad.core.data import category_keys, region_source, source_view, validate_image
from harnessad.inspection.routing import require_family

from .identity import MODE, SOURCE_FIELDS

def lineage_components(manifest):
    parents = {}
    def find(key):
        parents.setdefault(key, key)
        if parents[key] != key: parents[key] = find(parents[key])
        return parents[key]
    def union(a, b):
        a, b = find(a), find(b)
        parents[max(a, b)] = min(a, b)
    for row in manifest['rows']:
        root = 'sample:'+row['id']
        for view in [row]+row.get('views', []):
            keys = ['object:'+str(row['object_id'])]
            for name in ('sha256', 'parent_image_sha256', 'original_image_sha256'):
                if view.get(name): keys.append('file:'+view[name])
            for name in ('pixel_sha256', 'parent_pixel_sha256', 'original_pixel_sha256'):
                if view.get(name): keys.append('pixels:'+view[name])
            if view.get('parent_object_id'): keys.append('object:'+str(view['parent_object_id']))
            for alias in view.get('original_object_ids',[]):keys.append('object:'+str(alias))
            for key in keys: union(root, key)
    return {row['id']: find('sample:'+row['id']) for row in manifest['rows']}

def eligible_records(seal, manifest, target, category=None):
    groups = lineage_components(manifest)
    forbidden = {groups[r['id']] for r in manifest['rows']
                 if r['source'] == target or r['split'] != 'train'}
    records, exclusions = [], []
    for record in seal['records']:
        row = region_source(record, manifest)
        if row['source'] == target or groups[record['sample_id']] in forbidden:
            exclusions.append(record['id'])
        elif category is None or category.strip().casefold() in category_keys(row):
            records.append(record)
    return records, sorted(exclusions)

def audit_initialization(asset, allowed_sources):
    require_family(asset.get('family'))
    provenance = asset.get('provenance', {})
    if provenance.get('training_protocol') == MODE or provenance.get('region_snapshot'):
        raise ValueError('Cross-fold or previously harvested initialization is forbidden')
    if provenance.get('initialization_kind') not in ('public_foundation', 'source_only'):
        raise ValueError('Initialization needs explicit public_foundation/source_only provenance')
    if provenance.get('target_labels_used_for_checkpoint_selection') is not False:
        raise ValueError('Target-label checkpoint selection or unknown provenance is forbidden')
    for field in SOURCE_FIELDS:
        sources = provenance.get(field)
        if not isinstance(sources, list) or any(not isinstance(s, str) for s in sources):
            raise ValueError('Initialization must enumerate '+field)
        if set(sources) - set(allowed_sources):
            raise ValueError('Initialization exposes an excluded or undeclared source: '+field)
        if provenance['initialization_kind'] == 'public_foundation' and sources:
            raise ValueError('Foundation initialization cannot contain detector source exposure')
    if asset.get('bank') or asset.get('bank_dir'):
        raise ValueError('Initialization must not inherit a prebuilt reference bank')
    if not asset.get('files'):
        raise ValueError('Initialization must pin numerical model/code files')
    if provenance['initialization_kind'] == 'source_only':
        path = provenance.get('exposure_manifest')
        checksum = provenance.get('exposure_manifest_sha256')
        if not path or not checksum:
            raise ValueError('Source-only initialization requires a pinned exposure manifest')

def audit_initialization_lineage(asset, manifest, target):
    p = asset['provenance']
    if p['initialization_kind'] == 'public_foundation': return
    exposure = read_json(resolve(p['exposure_manifest']))
    if exposure.get('version') != 1 or not isinstance(exposure.get('rows'), list):
        raise ValueError('Invalid initialization exposure manifest')
    observed = {key: set() for key in SOURCE_FIELDS}
    combined = []
    for i, row in enumerate(manifest['rows']):
        combined.append(dict(row, id='campaign:'+str(i)))
    targets = {r['id'] for r in combined if r['source'] == target}
    exposure_ids = []
    roles = {'training': 'trained_sources', 'selection': 'selection_sources', 'reference': 'reference_sources'}
    for i, row in enumerate(exposure['rows']):
        if row.get('usage') not in roles or not all(row.get(k) for k in
                ('id', 'image', 'source', 'object_id', 'sha256', 'pixel_sha256', 'split', 'category')):
            raise ValueError('Initialization exposure needs explicit usage and image/object identity')
        observed[roles[row['usage']]].add(row['source'])
        for view in [row]+row.get('views', []):
            resolved = source_view(row, view['id'])
            validate_image(resolved)
        key = 'initialization:'+str(i)
        exposure_ids.append(key)
        combined.append(dict(row, id=key))
    if any(observed[k] != set(p[k]) for k in SOURCE_FIELDS):
        raise ValueError('Initialization source declarations do not match its exposure manifest')
    groups = lineage_components(dict(rows=combined))
    forbidden = {groups[key] for key in targets}
    if any(groups[key] in forbidden for key in exposure_ids):
        raise ValueError('Initialization exposed target image/object/derived aliases')
