from pathlib import Path

from harnessad.core.artifact_paths import materialize_resource, read_resource_layout
from harnessad.core.common import FrozenCodeChanged, digest, read_json
from harnessad.core.file_integrity import IMMUTABLE_FILES, verify_file
from harnessad.inspection.trace_summary import read_decision_evidence

def _episode(record):
    value = record.get('episode')
    if not isinstance(value, str):
        raise FrozenCodeChanged('Feedback Detection has no registered episode')
    folder = Path(value)
    if not folder.is_absolute() or folder.resolve() != folder:
        raise FrozenCodeChanged('Feedback Detection episode path changed')
    return folder

def resource_directory(record, summary):
    metadata = summary['resources']
    if metadata is None:
        return {}, []
    folder = _episode(record)
    layout = metadata['layout']
    manifest = metadata['manifest']
    verify_file(folder/layout['path'], layout['sha256'], cache=IMMUTABLE_FILES)
    pass
    path = folder/manifest['path']
    verify_file(path, manifest['sha256'], cache=IMMUTABLE_FILES)
    rows = read_json(path)
    if not isinstance(rows, list) or any(not isinstance(row, dict) or not isinstance(row.get('id'), str) for row in rows):
        raise FrozenCodeChanged('Feedback resource directory is invalid')
    resources = {row['id']: row for row in rows}
    roots = metadata['roots']
    if roots is None and not summary['complete']:
        roots = []
    if (len(resources) != len(rows) or not isinstance(roots, list)
            or any(not isinstance(root, str) or resources.get(root, {}).get('kind') != 'image' for root in roots)):
        raise FrozenCodeChanged('Feedback resource identities or original views changed')
    return resources, roots

def resource_array(record, resource):
    from harnessad.assessment.spatial import array

    return array(materialize_resource(_episode(record), resource))

def accepted_final(record, summary):
    if summary['terminal']['accepted_final'] is None:
        return {}, {}
    path = _episode(record)/'result.json'
    if path.is_symlink() or not path.is_file():
        raise FrozenCodeChanged('Feedback Detection result path changed')
    evidence = read_decision_evidence(record, summary)
    result = read_json(path)
    final = result.get('final')
    if (not isinstance(final, dict) or result.get('status') != record['status'] or result.get('episode') != record['episode'] or (result.get('memory_update') != record.get('memory_update')) or (record.get('prediction') != (final.get('judgment') if summary['complete'] else None)) or (record.get('findings', []) != final.get('findings', []))):
        raise FrozenCodeChanged('Feedback Detection result differs from its sealed final judgment')
    return final, evidence['decision']
