import hashlib
from pathlib import Path

from harnessad.core.common import FrozenCodeChanged, digest, read_json, sha
from harnessad.core.execution_events import DIRECTORY, execution_events
from harnessad.core.json_store import JsonStore
from harnessad.inspection.reference_build import PLAN_NAME, RECEIPT_NAME

RECORD_VERSION = 'immutable_detection_record_v5'
PROTOCOL = 'detection_trace_summary_v3'
EXPORT_NAME = 'trace_export.json'
SCORE_FACTS_NAME = 'detector_score_facts.json'
SCORE_FACTS_PROTOCOL = 'detector_score_facts_v2'
DECISION_EVIDENCE_NAME = 'decision_evidence_receipt.json'
DECISION_EVIDENCE_PROTOCOL = 'decision_evidence_receipt_v2'
SUMMARY_FILES = dict(score_facts=SCORE_FACTS_NAME, decision_evidence=DECISION_EVIDENCE_NAME,
                     reference_build_plan=PLAN_NAME, reference_build=RECEIPT_NAME)
DETECTOR_EVENTS = {'detector_catalog', 'detector_selection', 'detector_observation', 'detector_execution'}
BUDGET_REASONS = {'model_call_budget_exhausted', 'model_call_budget_final_turn',
                  'tool_call_budget_exhausted', 'crop_budget_exhausted'}

def episode_event_ref(task_id, episode_identity, event, payload=None):
    checksum = digest(event) if payload is None else hashlib.sha256(payload).hexdigest()
    return dict(kind='episode_event', task_id=task_id, episode_identity=episode_identity,
                seq=event['seq'], event_kind=event['kind'], sha256=checksum)

def _file_ref(folder, name):
    return dict(path=name, sha256=sha(folder / name))

def _historical_execution(folder, task_id, episode_identity, reference):
    from harnessad.core.file_integrity import IMMUTABLE_FILES, verify_file
    ORIGIN = 'detection_recovery_origin.json'
    ORIGIN_PROTOCOL = 'detection_recovery_episode_v1'

    path = folder / ORIGIN
    if reference.get('path') != str(path) or path.resolve() != path:
        raise FrozenCodeChanged('Recovered execution origin escaped its target episode')
    verify_file(path, reference['sha256'], cache=IMMUTABLE_FILES)
    origin = read_json(path)
    proof = origin.get('balanced_pending_prefix') or {}
    if (origin.get('protocol') != ORIGIN_PROTOCOL or origin.get('mode') != 'resume_pending'
            or origin.get('task_id') != task_id or origin.get('target_episode') != str(folder)
            or digest(origin.get('target_identity')) != episode_identity
            or origin.get('copied_state') is not True or origin.get('model_requests_started') is not False
            or proof.get('classification') not in ('sent_unknown', 'prepared_no_native_dispatch')
            or not isinstance(proof.get('source_execution_receipts'), dict)):
        raise FrozenCodeChanged('Recovered execution origin does not bind the verified pending prefix')

    identity_ref = origin['source_identity_ref']
    source_episode = origin['source_episode_ref']
    identity_path = Path(identity_ref['path'])
    source = identity_path.parent
    episode_path = source / 'episode.json'
    if (not identity_path.is_absolute() or identity_path.resolve() != identity_path
            or identity_path.name != 'identity.json' or source == folder or source_episode['path'] != str(episode_path)):
        raise FrozenCodeChanged('Historical detector execution owner changed')
    verify_file(identity_path, identity_ref['sha256'], cache=IMMUTABLE_FILES)
    verify_file(episode_path, source_episode['sha256'], cache=IMMUTABLE_FILES)
    original = read_json(identity_path)
    if original.get('sample_id') != task_id:
        raise FrozenCodeChanged('Historical detector execution belongs to another task or target execution')

    handoff_ref = origin['handoff_ref']
    verify_file(handoff_ref['path'], handoff_ref['sha256'], cache=IMMUTABLE_FILES)
    protected = read_json(handoff_ref['path'])['protected']
    episode_records = {}
    for file in JsonStore(episode_path, readonly=True).files()[1:]:
        checksum = protected.get(str(file))
        if checksum is None:
            raise FrozenCodeChanged('Historical detector execution lost a source episode transaction')
        verify_file(file, checksum, cache=IMMUTABLE_FILES)
        episode_records[str(file)] = checksum
    receipts = proof['source_execution_receipts']
    history = dict(origin=dict(path=ORIGIN, sha256=reference['sha256']), source_identity=identity_ref,
                   source_episode=source_episode, episode_records=episode_records,
                   episode_identity=digest(original), receipts=receipts)
    return history, execution_events(source, expected_refs=receipts)

def historical_execution_protected(folder, history):
    if history is None:
        return {}
    from harnessad.core.file_integrity import IMMUTABLE_FILES, verify_file

    identity = history['source_identity']
    episode = history['source_episode']
    episode_records = history['episode_records']
    directory = Path(identity['path']).parent / DIRECTORY
    receipts = history['receipts']
    origin = history['origin']
    if (directory.is_symlink() or {str(path) for path in directory.glob('*.json')} != set(receipts)
            or {str(path) for path in JsonStore(episode['path'], readonly=True).files()[1:]} != set(episode_records)):
        raise FrozenCodeChanged('Historical detector execution receipt membership changed')
    protected = {str(folder / origin['path']): origin['sha256'], identity['path']: identity['sha256'],
                 episode['path']: episode['sha256'], **episode_records, **receipts}
    for filename, checksum in protected.items():
        verify_file(filename, checksum, cache=IMMUTABLE_FILES)
    return protected

def _validate_historical_usage(record, source):
    history = (source or {}).get('historical_execution')
    if history is None:
        return
    usage = record.get('detector_usage') or {}
    inherited = [row.get('source_receipt') for row in usage.get('executions', ())
                 if row.get('execution_origin') == 'historical']
    if (len(inherited) != len(history['receipts'])
            or any(not isinstance(row, dict) or set(row) != {'path', 'sha256'} for row in inherited)
            or {row['path']: row['sha256'] for row in inherited} != history['receipts']):
        raise FrozenCodeChanged('Historical detector telemetry does not match the original execution membership')

def _signature(path):
    if path.is_symlink():
        raise FrozenCodeChanged('Detection export cannot follow a source symlink')
    stat = path.stat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]

def verify_export_files(folder, material):
    for name, signature in material['file_signatures'].items():
        path = folder / name
        if not path.resolve().is_relative_to(folder.resolve()) or not path.is_file():
            raise ValueError('Detection archive file is missing or outside its folder')
