from copy import deepcopy
from pathlib import Path
import re

from harnessad.core.common import FrozenCodeChanged, digest, read_json
from harnessad.core.execution_events import DIRECTORY

from .sources import (
    DECISION_EVIDENCE_NAME, DECISION_EVIDENCE_PROTOCOL, EXPORT_NAME, PROTOCOL, RECORD_VERSION,
    SCORE_FACTS_NAME, SCORE_FACTS_PROTOCOL, SUMMARY_FILES, _validate_historical_usage,
    verify_export_files,
)

def exported_observation(folder):
    path = folder / EXPORT_NAME
    if not path.is_file():
        return None
    value = read_json(path)
    value.pop('identity', None)
    verify_export_files(folder, value)
    return value

def seal_summary(record, result, material, protected):
    complete = result['status'] == 'complete'
    usage = dict(tokens=deepcopy(result.get('usage')) or None,
                 elapsed_seconds=result.get('elapsed_seconds'), budget=deepcopy(result.get('detection_budget')))
    if material is None:
        if complete:
            raise FrozenCodeChanged('Complete Detection has no exported trace observations')
        body = dict(task_id=record['id'], episode_identity=None, model=None, tools=None, detectors=None,
                    signals=[], resources=None, source=None, **dict.fromkeys(SUMMARY_FILES))
        terminal = dict(accepted_final=None, reason=result.get('error'), ref=None)
    else:
        body = {key: deepcopy(material[key]) for key in
                ('task_id', 'episode_identity', 'model', 'tools', 'detectors', 'signals', 'resources', 'source', *SUMMARY_FILES)}
        body['source']['episode_sha256'] = protected[str(Path(record['episode']) / material['source']['episode_file'])]
        body['source']['episode_records'] = {name:protected[str(Path(record['episode'])/name)]
            for name in material['file_signatures'] if name.startswith('episode.records/')}
        accepted = material['accepted']
        if complete and accepted is None:
            raise FrozenCodeChanged('Complete Detection lacks its accepted final judgment event')
        termination = material['termination'] or {}
        terminal = dict(accepted_final=accepted['ref'] if accepted else None,
                        reason=termination.get('reason') if not complete else None,
                        ref=termination.get('ref') if not complete else None)
    body.update(protocol=PROTOCOL, status=result['status'], complete=complete,
                missing=[] if material is not None else ['trace_observation'], terminal=terminal, usage=usage)
    result_summary = dict(body, identity=digest(body))
    validate_trace_summary(dict(record, trace_summary=result_summary), protected=protected)
    _validate_historical_usage(record, result_summary['source'])
    _validate_online_reference(result_summary, result)
    return result_summary

def _checksum(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None

def validate_trace_summary(record, protected=None, episode_identity=None):
    def require(condition):
        if not condition:
            raise FrozenCodeChanged('Detection trace summary is missing or changed')

    summary = record.get('trace_summary')
    require(isinstance(summary, dict) and summary.get('protocol') == PROTOCOL
            and summary.get('status') == record['status']
            and summary.get('complete') is (record['status'] == 'complete')
            and {'source', 'terminal', 'resources', 'signals', 'missing', *SUMMARY_FILES} <= summary.keys()
            and isinstance(summary['terminal'], dict) and isinstance(summary['signals'], list)
            and {'accepted_final', 'ref', 'reason'} <= summary['terminal'].keys())
    source = summary['source']
    terminal = summary['terminal']
    if source is None:
        require(not summary['complete'] and summary['missing'] == ['trace_observation']
                and summary['resources'] is None and summary['episode_identity'] is None
                and terminal['accepted_final'] is None and terminal['ref'] is None
                and not summary['signals'] and not any(summary[key] for key in SUMMARY_FILES))
        return summary
    require(isinstance(source, dict) and isinstance(summary['resources'], dict)
            and {'events', 'execution_receipts'} <= source.keys()
            and isinstance(source['execution_receipts'], list))
    execution_root = source.get('execution_root')
    require(isinstance(execution_root, str) and Path(execution_root).is_absolute()
            and '..' not in Path(execution_root).parts
            and not summary['missing'])

    def check_file(reference, path, base=None):
        require(isinstance(reference, dict) and isinstance(reference.get('path'),str))

    check_file(source['events'], 'events.jsonl')
    for key, filename in SUMMARY_FILES.items():
        reference = summary[key]
        if reference is not None:
            check_file(reference, filename)
    require(isinstance(summary['score_facts'], dict) and type(summary['score_facts'].get('count')) is int
            and summary['score_facts']['count'] >= 0
            and (summary['reference_build'] is None or summary['reference_build_plan'] is not None))
    resources = summary['resources']
    check_file(resources['layout'], 'resource_layout.json')
    check_file(resources['manifest'], 'resources.json')
    if resources['aliases'] is not None:
        check_file(resources['aliases'], 'resource_aliases.json')
    receipts = {}
    for reference in source['execution_receipts']:
        path = reference.get('path')
        require(isinstance(path, str) and re.fullmatch(rf'{DIRECTORY}/[0-9]{{20}}_[0-9a-f]{{32}}\.json', path)
                and path not in receipts and reference.get('kind') == 'execution_receipt'
                and reference.get('event_kind') == 'detector_execution')
        check_file(reference, path, Path(execution_root))
        receipts[path] = reference

    if 'historical_execution' in source:
        ORIGIN = 'detection_recovery_origin.json'

        history = source['historical_execution']
        require(isinstance(history, dict) and set(history) == {
            'origin', 'source_identity', 'source_episode', 'episode_records', 'episode_identity', 'receipts'})
        check_file(history['origin'], ORIGIN)
        identity = history['source_identity']
        episode = history['source_episode']
        require(isinstance(identity, dict) and isinstance(identity.get('path'), str)
                and isinstance(history['episode_records'], dict) and isinstance(history['receipts'], dict))
        path = Path(identity['path'])
        require(path.is_absolute() and '..' not in path.parts and path.name == 'identity.json'
                and path.parent not in (Path(execution_root), Path(record['episode'])))
        require(isinstance(episode, dict) and episode.get('path') == str(path.parent/'episode.json')
                and _checksum(episode.get('sha256')))
        for filename, checksum in history['episode_records'].items():
            transaction = Path(filename)
            require(transaction.parent == path.parent/'episode.records'
                    and re.fullmatch(r'[0-9]{12}\.json', transaction.name) is not None
                    and _checksum(checksum) and (protected is None or protected.get(filename) == checksum))
        for filename, checksum in history['receipts'].items():
            receipt = Path(filename)
            require(receipt.parent == path.parent/DIRECTORY
                    and re.fullmatch(r'[0-9]{20}_[0-9a-f]{32}\.json', receipt.name) is not None
                    and _checksum(checksum))
        require(summary['detectors'].get('executions') ==
                dict(historical=len(history['receipts']), native=len(receipts)))

    def check_ref(reference):
        require(isinstance(reference, dict))
        if reference.get('kind') == 'episode_event':
            require(type(reference.get('seq')) is int and reference['seq'] > 0
                    and isinstance(reference.get('event_kind'), str))
        else:
            require(reference.get('kind') == 'execution_receipt')

    for reference in (terminal['accepted_final'], terminal['ref']):
        if reference is not None:
            check_ref(reference)
    if summary['complete']:
        require(terminal['accepted_final'] is not None and terminal['accepted_final']['event_kind'] == 'accepted_final'
                and summary['decision_evidence'] is not None)
    for signal in summary['signals']:
        require(isinstance(signal, dict) and isinstance(signal.get('kind'), str)
                and isinstance(signal.get('refs'), list)
                and type(signal.get('count')) is int and signal['count'] >= len(signal['refs'])
                and 0 < len(signal['refs']) <= 3)
        for reference in signal['refs']:
            check_ref(reference)
    return summary

def read_score_facts(record):
    from harnessad.core.file_integrity import IMMUTABLE_FILES, verify_file
    summary = validate_trace_summary(record)
    reference = summary['score_facts']
    if reference is None:
        return None
    path = Path(record['episode'])/SCORE_FACTS_NAME
    verify_file(path, reference['sha256'], cache=IMMUTABLE_FILES)
    value = read_json(path)
    if (value.get('protocol') != SCORE_FACTS_PROTOCOL or not isinstance(value.get('rows'), list)
            or len(value['rows']) != reference['count']):
        raise FrozenCodeChanged('Detector score fact metadata changed')
    return value

def read_decision_evidence(record, summary):
    from harnessad.core.file_integrity import IMMUTABLE_FILES, verify_file
    reference = summary['decision_evidence']
    if reference is None:
        raise FrozenCodeChanged('Completed Detection lost its decision evidence')
    path = Path(record['episode']) / DECISION_EVIDENCE_NAME
    if not path.is_absolute() or path.resolve() != path:
        raise FrozenCodeChanged('Detection decision evidence path changed')
    verify_file(path, reference['sha256'], cache=IMMUTABLE_FILES)
    value = read_json(path)
    if value.get('protocol') != DECISION_EVIDENCE_PROTOCOL:
        raise FrozenCodeChanged('Detection decision evidence changed')
    return value

def _validate_online_reference(summary, result):
    if summary['complete'] and (result.get('identity') or {}).get('online_snapshot') is not None:
        update = result.get('memory_update') or {}
        reference = result.get('reference_build_receipt') or {}
        if (update.get('status') != 'committed' or summary['reference_build'] is None or
                not reference):
            raise FrozenCodeChanged('Completed online Detection lost its reference build receipt')

def validate_record_trace(value, *, episode_identity=None):
    if (value.get('version') != RECORD_VERSION or value['record']['episode'] != value['episode']
            or value['record']['status'] != value['result']['status']):
        raise FrozenCodeChanged('Detection record does not bind a current trace summary')
    summary = validate_trace_summary(value['record'], value['protected'], episode_identity)
    _validate_historical_usage(value['record'], summary['source'])
    _validate_online_reference(summary, value['result'])
    return summary
