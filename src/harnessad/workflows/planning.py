from collections import defaultdict
import math

from harnessad.core.common import digest

def category(row):
    return row['source'] + '/' + row.get('canonical_category', row['category']).strip().casefold()

def freeze(value):
    return dict(value, identity=digest(value))

def manifest(rows, parent, scope):
    sources = {r['source'] for r in rows}
    if len(sources) != 1:
        raise ValueError('One RSI campaign must select exactly one dataset source')
    return freeze(dict(version=1, source=next(iter(sources)), scope=scope,
        parent_manifest=parent, protocol='adaptation', rows=rows))

def make_plan(parent, *, source=None, panel_objects_per_label=8, seed=42):
    if type(panel_objects_per_label) is not int or panel_objects_per_label < 1:
        raise ValueError('Positive panel object count required')
    pass
    rows = [r for r in parent['rows'] if source is None or r['source'] == source]
    if not rows or any(r.get('split') != 'development' or type(r.get('label')) is not int or r['label'] not in (0, 1) for r in rows):
        raise ValueError('Category RSI consumes development rows only')
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate task ID')
    from harnessad.core.isolation import components
    selected={r['id'] for r in rows};connected=[]
    for group in components(parent['rows']):
        if not any(r['id'] in selected for r in group):continue
        if any(r['id'] not in selected or r.get('split')!='development' for r in group):
            raise ValueError('Selected source has an excluded/test connected component')
        connected.append(group)
    buckets = defaultdict(list)
    for group in connected:
        cats, labels = {category(r) for r in group}, {r['label'] for r in group}
        if len(cats) != 1 or len(labels) != 1:
            raise ValueError('Conflicting category/label within a physical-image component')
        key = (next(iter(cats)), next(iter(labels)))
        buckets[key].append(group)
    panel_ids = set()
    cats = sorted({category(r) for r in rows})
    for cat in cats:
        for label in (0, 1):
            groups = buckets[(cat, label)]
            if len(groups) < 2:
                raise ValueError('Each category/label needs at least two independent objects: '+cat)
            groups.sort(key=lambda g:digest([seed, sorted(r['id'] for r in g)]))
            count = min(panel_objects_per_label, max(1, math.ceil(len(groups)*.2)), len(groups)-1)
            panel_ids.update(r['id'] for g in groups[:count] for r in g)
    panel = manifest([r for r in rows if r['id'] in panel_ids], parent['identity'], 'fixed_development_selection_panel')
    rounds = []
    for cat in cats:
        batch = [r for r in rows if category(r) == cat and r['id'] not in panel_ids]
        rounds.append(dict(category=cat, manifest=manifest(batch, parent['identity'], 'complete_declared_category_discovery'),
            normal=sum(r['label'] == 0 for r in batch), anomalous=sum(r['label'] == 1 for r in batch)))
    return freeze(dict(version=1, parent_manifest=parent['identity'], source=source,
        boundary='source/canonical_category', seed=seed, panel_objects_per_label=panel_objects_per_label,
        panel=panel, rounds=rounds, rows=len(rows),
        historical_exposure='Previously used development pool; this is not an unseen final benchmark',
        isolation_scope='discovery versus selection: physical objects and all selected image/pixel identities',
        detector_training_exposure_audited=False,
        limits=dict(api_inflight=14, api_queue=8, episode_window=22),
        candidates_per_round=2, detector_training=False))

def assert_complete(report, scope):
    pass
    expected = {r['id']:r for r in scope['rows']}
    records = report['records']
    if len(records) != len(expected) or {r['id'] for r in records} != set(expected):
        raise ValueError('Every declared task must finish processing before component diagnosis or private audit')
    for row in records:
        original = expected[row['id']]
        if any(row[k] != original[k] for k in ('label', 'source', 'category', 'object_id')):
            raise ValueError('Evaluation truth/grouping changed')
        if any(row.get(k) != original.get(k) for k in ('canonical_category', 'category_aliases')):
            raise ValueError('Canonical category metadata changed')
    completion = report.get('completion', {})
    if completion.get('status') != 'finished' or completion.get('processed') != len(records) or completion.get('planned') != len(records):
        raise ValueError('Missing completion barrier')

def assert_successful_detection(report, scope):
    assert_complete(report,scope)
    failed=[row['id'] for row in report['records']
        if row.get('status')!='complete' or row.get('prediction') not in ('normal','anomalous')]
    if failed:
        raise ValueError('Evolution requires every declared detection to complete successfully; '
            f'{len(failed)} incomplete or invalid tasks: '+', '.join(failed[:8]))

def scores(report):
    from harnessad.assessment.evaluation import metrics
    groups = defaultdict(list)
    for row in report['records']:
        groups[category(row)].append(row)
    values = {cat:metrics(rows) for cat, rows in groups.items()}
    if not values or any(v['mean_ba'] is None for v in values.values()):
        raise ValueError('Every panel category must contain both labels')
    return dict(macro_ba=sum(v['mean_ba'] for v in values.values())/len(values),
        by_category={k:v['mean_ba'] for k,v in values.items()},
        tokens=sum(v['total_tokens'] for v in values.values()), coverage=metrics(report['records'])['coverage'])

def validate_parent_manifest(parent):
    if not isinstance(parent, dict) or not isinstance(parent.get('rows'), list) or not parent['rows']:
        raise ValueError('A nonempty parent manifest is required')
    try:
        identity = digest({k:v for k,v in parent.items() if k != 'identity'})
    except (ValueError, TypeError) as exc:
        raise ValueError('Parent manifest must contain JSON data') from exc
    pass
    rows = parent['rows']
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError('Parent manifest rows must be objects')
        for field in ('id', 'source', 'category', 'object_id', 'split'):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError('Parent manifest requires a nonempty '+field)
        canonical = row.get('canonical_category', row['category'])
        if not isinstance(canonical, str) or not canonical.strip():
            raise ValueError('Parent manifest has an invalid canonical category')
        if type(row.get('label')) is not int or row['label'] not in (0, 1):
            raise ValueError('Parent manifest requires binary integer labels')
        if not isinstance(row.get('views', []), list) or any(not isinstance(v, dict) for v in row.get('views', [])):
            raise ValueError('Selected author views must be a list of objects')
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate parent task IDs')
    from harnessad.core.isolation import components
    groups = components(rows)
    for group in groups:
        if len({r['split'] for r in group}) != 1:
            raise ValueError('A physical-image lineage component crosses data splits')
        if (len({r['source'] for r in group}) != 1 or len({category(r) for r in group}) != 1 or
                len({r['label'] for r in group}) != 1):
            raise ValueError('Conflicting source/category/label within a physical-image lineage component')
    return groups

def combined_manifest(rows, parent, scope, *, sources=None):
    rows = list(rows)
    present = {row['source'] for row in rows}
    if not rows:
        raise ValueError('A combined manifest requires selected tasks')
    ordered = sorted(present) if sources is None else list(sources)
    if (not ordered or len(ordered) != len(set(ordered)) or set(ordered) != present or
            any(not isinstance(value, str) or not value for value in ordered)):
        raise ValueError('Combined manifest sources must match the selected tasks')
    return freeze(dict(version=2, source=ordered[0] if len(ordered) == 1 else 'mixed',
        sources=ordered, scope=scope, parent_manifest=parent, protocol='adaptation', rows=rows))
