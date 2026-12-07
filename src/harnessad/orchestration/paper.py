from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from harnessad.core.common import FrozenCodeChanged, digest, read_json, write_json
from harnessad.core.prompt_templates import load_prompt
from harnessad.core.task_response_buffer import response_task
from harnessad.layout import PACKAGE_ROOT
from harnessad.learning.paper_policy import (
    COMPONENTS, component_versions, instruction, publish_experiment_policy, read_experiment_policy,
    read_version, save_version, version,
)
from harnessad.transport.api_archive import api_scope

NORMAL_THRESHOLD = 'normal_confidence_threshold'
PROPOSAL_FIELDS = ('component', 'instruction', 'reason', 'task_ids')

def load_evolution_constraints():
    path = PACKAGE_ROOT / 'Constraint.json'
    rules = read_json(path)
    text_fields = {'common', 'audit', 'maintainer', 'maintainer_memory',
                   'review', 'integrate', 'detector_consensus'}
    list_fields = {'requirements', 'detection_prompts'}
    if (not isinstance(rules, dict) or rules.keys() != text_fields | list_fields
            or any(not isinstance(rules[key], str) or not rules[key].strip() for key in text_fields)
            or any(not isinstance(rules[key], list) or any(not isinstance(item, str) or not item.strip()
                   for item in rules[key]) for key in list_fields)
            or not rules['detection_prompts']):
        raise ValueError(f'Invalid Evolution constraints in {path}')
    return dict(rules, detection_prompts=[load_prompt(name).strip() for name in rules['detection_prompts']])

def sealed_receipt(path, binding, compute):
    path = Path(path)
    if path.is_file():
        saved = read_json(path)
        body = {key: value for key, value in saved.items() if key != 'identity'}
        if saved.get('identity') != digest(body) or body.get('binding') != binding:
            raise FrozenCodeChanged(f'Receipt changed: {path.name}')
        return saved
    body = dict(binding=binding, result=compute())
    saved = dict(body, identity=digest(body))
    write_json(path, saved)
    return saved

def trajectory_class(result, label):
    if result.get('status') == 'incomplete' and not result.get('final'):
        return 'IET'
    if result.get('status') != 'complete' or (result.get('final') or {}).get('judgment') not in (
            'normal', 'anomalous'):
        raise ValueError('Evolution requires a sealed terminal outcome for each declared task')
    return 'CPT' if (result['final']['judgment'] == 'anomalous') == bool(label) else 'IPT'

def _object(value, fields):
    if not isinstance(value, dict) or set(value) != set(fields):
        raise ValueError(f'Expected JSON fields: {", ".join(fields)}')
    return value

def _evidence(value, allowed, *, deduplicate=False):
    if not isinstance(value, list) or not all(isinstance(item, str) and item in allowed for item in value):
        raise ValueError('Use only task IDs from the supplied trajectory evidence')
    if deduplicate:
        return list(dict.fromkeys(value))
    if len(set(value)) != len(value):
        raise ValueError('Repeated trajectory reference')
    return value

def _audit_task_id(task_id, evidence):
    if not isinstance(task_id, str) or task_id in evidence:
        return task_id
    match = re.fullmatch(r'real3d:real3d_([0-9]{1,7})', task_id)
    if match:
        return 'real3d:real3d_' + match[1].zfill(8)
    return task_id

def _audit_response(value, evidence):
    _object(value, COMPONENTS)
    for row in value.values():
        _object(row, ('finding', 'task_ids'))
        instruction(row['finding'])
        task_ids = row['task_ids']
        if isinstance(task_ids, list):
            task_ids = [_audit_task_id(task_id, evidence) for task_id in task_ids]
        row['task_ids'] = _evidence(task_ids, evidence, deduplicate=True)
    return value

def _is_confidence(value):
    return type(value) in (int, float) and 0 <= value <= 1

def _admission_evidence(records, cited, current_threshold):
    for task_id in cited:
        record = records[task_id]
        if record['classification'] not in ('CPT', 'IPT'):
            continue
        for fact in record.get('dino_admissions', []):
            if (not _is_confidence(fact['confidence']) or not _is_confidence(fact['threshold'])
                    or fact['threshold'] != current_threshold or type(fact['admitted']) is not bool):
                continue
            passed = fact['confidence'] >= current_threshold
            if fact['judgment'] == 'normal' and fact['admitted'] == passed:
                return True
            if fact['judgment'] == 'anomalous':
                if fact['admitted'] and passed:
                    return True
                if (not fact['admitted'] and not passed
                        and fact['evidence_gap'] == 'anomaly_complement_confidence_below_threshold'):
                    return True
    return False

def _deduplicated_admission_objects(records, current_threshold):
    objects = {}
    for task_id, record in records.items():
        if record.get('classification') not in ('CPT', 'IPT') or record.get('label') not in (0, 1):
            continue
        facts = [
            fact for fact in record.get('dino_admissions', [])
            if (_is_confidence(fact.get('confidence')) and _is_confidence(fact.get('threshold'))
                and fact['threshold'] == current_threshold and type(fact.get('admitted')) is bool)
        ]
        if not facts:
            continue
        source = str(record.get('source') or '').strip().casefold()
        category = str(record.get('category') or '').strip().casefold()
        object_id = record.get('object_id')
        key = (source, str(object_id)) if object_id is not None else ('task', task_id)
        entry = objects.setdefault(key, dict(
            key=key,
            subclass=(source, category),
            label=int(record['label']),
            facts=[],
        ))
        entry['label'] = max(entry['label'], int(record['label']))
        entry['facts'].extend(facts)
    return list(objects.values())

def _memory_cv_eligible(records, current_threshold):
    objects = _deduplicated_admission_objects(records, current_threshold)
    normals = sum(1 for item in objects if item['label'] == 0)
    anomalies = sum(1 for item in objects if item['label'] == 1)
    return normals >= 10 and anomalies >= 10

def _fold_balanced_error(fold_objects, threshold):
    normal_errors = []
    anomaly_errors = []
    for item in fold_objects:
        admitted_normal = any(
            fact.get('judgment') == 'normal' and fact['confidence'] >= threshold
            for fact in item['facts']
        )
        if item['label'] == 0:
            normal_errors.append(0.0 if admitted_normal else 1.0)
        else:
            anomaly_errors.append(1.0 if admitted_normal else 0.0)
    if not normal_errors or not anomaly_errors:
        return None
    return 0.5 * (sum(normal_errors) / len(normal_errors) + sum(anomaly_errors) / len(anomaly_errors))

def _memory_threshold_gate(records, current_threshold, proposed_threshold):
    objects = _deduplicated_admission_objects(records, current_threshold)
    normals = [item for item in objects if item['label'] == 0]
    anomalies = [item for item in objects if item['label'] == 1]
    if len(normals) < 10 or len(anomalies) < 10:
        return False
    by_subclass = {}
    for item in objects:
        by_subclass.setdefault(item['subclass'], []).append(item)
    loso_folds = [
        rows for rows in by_subclass.values()
        if any(r['label'] == 0 for r in rows) and any(r['label'] == 1 for r in rows)
    ]
    if len(loso_folds) >= 2:
        folds = loso_folds
        strict_per_fold = True
    else:
        ordered_n = sorted(normals, key=lambda item: item['key'])
        ordered_a = sorted(anomalies, key=lambda item: item['key'])
        folds = [ordered_n[i::5] + ordered_a[i::5] for i in range(5)]
        strict_per_fold = False
    base_errors = []
    prop_errors = []
    for fold in folds:
        base_err = _fold_balanced_error(fold, current_threshold)
        prop_err = _fold_balanced_error(fold, proposed_threshold)
        if base_err is None or prop_err is None:
            continue
        if strict_per_fold and prop_err > base_err + 1e-12:
            return False
        base_errors.append(base_err)
        prop_errors.append(prop_err)
    if not base_errors:
        return False
    return (sum(prop_errors) / len(prop_errors)) < (sum(base_errors) / len(base_errors)) - 1e-12

def _proposal(value, component, current, allowed, failures, records):
    fields = PROPOSAL_FIELDS
    if isinstance(value, dict) and NORMAL_THRESHOLD in value:
        if component != 'memory':
            raise ValueError('Only Memory may propose a normal confidence threshold')
        fields = (*fields, NORMAL_THRESHOLD)
    _object(value, fields)
    if value['component'] != component:
        raise ValueError('Maintainer attempted to edit another component')
    instruction(value['reason'])
    cited = _evidence(value['task_ids'], allowed)
    text = value['instruction']
    if text is not None:
        text = instruction(text)
    text_changed = text is not None and text != current['instruction']
    if text_changed:
        if not (set(cited) & failures):
            raise ValueError('An instruction change must address an audited IPT or IET')
        if any(task_id in text for task_id in records if len(task_id) >= 8):
            raise ValueError('Component instructions cannot encode task identities')
        if any(marker in text for marker in ('file://', '/artifacts/', '/tmp/', '```')):
            raise ValueError('Component revisions must be portable instructions')

    threshold = value.get(NORMAL_THRESHOLD)
    threshold_changed = False
    if threshold is not None:
        if not _is_confidence(threshold):
            raise ValueError('Normal confidence threshold must be a finite number between 0 and 1')
        threshold = float(threshold)
        current_threshold = current[NORMAL_THRESHOLD]
        threshold_changed = threshold != current_threshold
        if threshold_changed and not _admission_evidence(records, cited, current_threshold):
            raise ValueError('A confidence threshold change must cite a current DINO admission fact')
        if threshold_changed and not _memory_threshold_gate(records, current_threshold, threshold):
            raise ValueError('A confidence threshold change requires at least 10 normal and 10 anomalous deduplicated objects with held-out balanced-error reduction')

    status = 'retain' if text is None and threshold is None else 'unchanged'
    if text_changed or threshold_changed:
        status = 'revision'
    result = dict(value, instruction=text, status=status, rejection=None)
    if component == 'memory':
        result[NORMAL_THRESHOLD] = threshold
    return result

def _role_request_id(authority, task_id, role, attempt, *, named):
    if named:
        return f'{task_id}-{role.replace("/", "-")}-{attempt + 1}'
    return digest([authority, task_id, role, attempt])

def _checked_conclusion(item, validate, component, authority, task_id):
    fields = (*PROPOSAL_FIELDS, NORMAL_THRESHOLD) if component == 'memory' else PROPOSAL_FIELDS
    _object(item, (*fields, 'status', 'rejection'))
    if item['status'] != 'contract_rejected':
        expected = validate({field: item[field] for field in fields})
        if item != expected:
            raise ValueError('Maintainer conclusion differs from its validated proposal')
        return
    if (item['component'] != component or item['instruction'] is not None or item['task_ids'] != []
            or item.get(NORMAL_THRESHOLD) is not None):
        raise ValueError('A rejected maintainer submission cannot authorize a proposal')
    instruction(item['reason'])
    rejection = _object(item['rejection'], ('attempts',))
    attempts = rejection['attempts']
    if not isinstance(attempts, list) or len(attempts) != 2:
        raise ValueError('A contract rejection requires both maintainer attempts')
    for index, attempt in enumerate(attempts):
        _object(attempt, ('request_id', 'error', 'response_excerpt'))
        if (attempt['request_id'] != digest([authority, task_id, 'maintainer/' + component, index])
                or not isinstance(attempt['error'], str) or not attempt['error']
                or not isinstance(attempt['response_excerpt'], str)):
            raise ValueError('Maintainer contract rejection evidence changed')

def _review(value):
    _object(value, ('accept', 'reason'))
    if type(value['accept']) is not bool:
        raise ValueError('Review accept must be boolean')
    instruction(value['reason'])
    return value

def _integration(value, approved):
    _object(value, ('adopt', 'reason'))
    try:
        _evidence(value['adopt'], approved)
    except ValueError:
        raise ValueError('Select each adopted component once from the approved revision names') from None
    instruction(value['reason'])
    return value

class RoleContractError(ValueError):
    def __init__(self, role, attempts):
        super().__init__(f"{role} did not satisfy its response contract: {attempts[-1]['error']}")
        self.attempts = attempts

def _role(client_factory, authority, role, task_id, payload, prompt, validate, *, named=False,
          fixed_decision=False, constraints=None):
    if constraints is None:
        constraints = load_evolution_constraints()
    sections = [prompt]
    if constraints['requirements']:
        sections.append('Project requirements\n' + '\n'.join(constraints['requirements']))
    if fixed_decision:
        sections.extend([constraints['detector_consensus'], *constraints['detection_prompts']])
    sections.append(constraints['common'])
    with api_scope(agent='evolution/' + role, authority='discovery_learning',
                   workflow=authority, task_id=task_id), response_task():
        client = client_factory()
        messages = [
            dict(role='system', content='\n\n'.join(sections)),
            dict(role='user', content=json.dumps(payload, ensure_ascii=False, allow_nan=False)),
        ]
        attempts = []
        for attempt in range(2):
            request_id = _role_request_id(authority, task_id, role, attempt, named=named)
            response = client.complete(messages, [], request_id)
            content = ''
            try:
                choice = response['choices'][0]
                content = choice['message']['content']
                if choice.get('finish_reason') == 'length':
                    raise ValueError('The supplied response was truncated')
                return validate(json.loads(content))
            except (IndexError, KeyError, TypeError, ValueError) as exc:
                excerpt = str(content)[:16000]
                attempts.append(dict(request_id=request_id, error=str(exc), response_excerpt=excerpt))
                if attempt == 1:
                    raise RoleContractError(role, attempts) from exc
                messages.append(dict(role='assistant', content=excerpt))
                messages.append(dict(role='user', content=f'Correct this contract error: {exc}'))
    raise AssertionError('Role completion fell through')

def _component_summary(proposal, review):
    item = proposal['result']
    status = item['status']
    if status == 'contract_rejected':
        decision = 'contract_rejected'
    elif not review['result']['accept']:
        decision = 'rejected'
    else:
        decision = 'approved' if status == 'revision' else 'retain'
    summary = dict(component=item['component'], proposal=proposal['identity'], review=review['identity'],
                   decision=decision, instruction=item['instruction'] if decision == 'approved' else None)
    if item['component'] == 'memory':
        summary[NORMAL_THRESHOLD] = item[NORMAL_THRESHOLD] if decision == 'approved' else None
    return summary

def _audit_trajectory_view(record):
    view = dict(record)
    steps = view.get('trajectory')
    if not isinstance(steps, list) or len(steps) <= 20:
        return view
    critical_kinds = {'initial_detector_consensus', 'detector_observation', 'failure',
                      'detection_terminated', 'direct_submission_rejected'}
    head_indices = set(range(6))
    tail_indices = set(range(len(steps) - 10, len(steps)))
    selected_indices = sorted(
        head_indices
        | tail_indices
        | {idx for idx, item in enumerate(steps)
           if isinstance(item, dict) and item.get('kind') in critical_kinds}
    )
    trimmed = []
    for idx in selected_indices:
        item = steps[idx]
        if isinstance(item, dict):
            entry = dict(item)
            for key in ('text', 'reasoning', 'detail'):
                if isinstance(entry.get(key), str) and len(entry[key]) > 600:
                    entry[key] = entry[key][:600]
            trimmed.append(entry)
        else:
            trimmed.append(item)
    view['trajectory'] = trimmed
    view['trajectory_truncated_from'] = len(steps)
    view['omitted_middle_steps'] = len(steps) - len(selected_indices)
    return view

def _dispositions(summary, adopted, current_threshold, next_threshold):
    outcomes = {'approved': 'approved_not_adopted', 'rejected': 'review_rejected',
                'retain': 'retained', 'contract_rejected': 'contract_rejected'}
    dispositions = []
    for item in summary:
        name = item['component']
        row = dict(component=name, proposal=item['proposal'], review=item['review'],
                   decision='adopted' if name in adopted else outcomes[item['decision']])
        if name == 'memory' and current_threshold != next_threshold:
            row[NORMAL_THRESHOLD] = dict(before=current_threshold, after=next_threshold)
        dispositions.append(row)
    return dispositions

class State(TypedDict):
    group: int
    policy: str

@dataclass
class Evolution:
    root: Path
    authority: str
    groups: list
    detect_group: object
    client_factory: object
    maintainer_workers: int = 4
    version_store: Path | None = None
    progress: object = None
    project_root: Path | None = None
    detector_consensus: bool = False

    def __post_init__(self):
        if self.version_store is None:
            self.version_store = self.root / 'versions'
        self.constraints = load_evolution_constraints()

    def _path(self, state):
        return self.root / 'iterations' / f'{state["group"] + 1:04d}'

    def _binding(self, state):
        return dict(protocol='harnessad_paper_evolution_v3', run=self.authority,
                    group=state['group'], policy=state['policy'])

    def _version(self, state):
        path = self.version_store / (state['policy'] + '.json')
        return read_experiment_policy(path) if self.progress is not None else read_version(path)

    def _receipt(self, path, binding, compute):
        if self.progress is None:
            return sealed_receipt(path, binding, compute)
        if path.is_file():
            return read_json(path)
        result = dict(binding=binding, result=compute(), identity=path.relative_to(self.root).as_posix())
        write_json(path, result)
        return result

    def _role_slot(self, state, name):
        return f'group-{state["group"] + 1:04d}-{name}'

    def _phase(self, phase):
        if self.progress is not None:
            self.progress.update(phase=phase)

    def detect(self, state):
        path = self._path(state)
        def run():
            records = self.detect_group(state['group'], self._version(state))
            declared = [row['id'] for row in self.groups[state['group']]]
            if self.progress is None and [row['task_id'] for row in records] != declared:
                raise FrozenCodeChanged('Detection receipts do not cover the sealed group in order')
            return records
        self._receipt(path / 'detection.json', self._binding(state), run)
        self._phase('audit')
        return {}

    def audit(self, state):
        path = self._path(state)
        binding = self._binding(state)
        detection = self._receipt(path / 'detection.json', binding, lambda: self._missing('detection'))
        records = detection['result']
        policy = self._version(state)
        compact_records = [_audit_trajectory_view(row) for row in records]
        payload = dict(components=COMPONENTS, current=policy['components'], trajectories=compact_records)
        ids = {row['task_id'] for row in records}
        named = self.progress is not None
        task_id = self._role_slot(state, 'audit') if named else digest(binding)
        self._receipt(path / 'audit.json', dict(binding, detection=detection['identity']),
            lambda: _role(self.client_factory, self.authority, 'audit', task_id, payload,
                self.constraints['audit'],
                lambda value: _audit_response(value, ids), named=named,
                fixed_decision=self.detector_consensus, constraints=self.constraints))
        self._phase('dispatch')
        return {}

    @staticmethod
    def _missing(name):
        raise FrozenCodeChanged(f'Missing prior {name} receipt')

    def _audited_group(self, path, binding):
        detection = self._receipt(path / 'detection.json', binding, lambda: self._missing('detection'))
        audit = self._receipt(path / 'audit.json', dict(binding, detection=detection['identity']),
                               lambda: self._missing('audit'))
        records = {row['task_id']: row for row in detection['result']}
        if self.progress is None:
            _audit_response(audit['result'], records)
        failures = {task for task, row in records.items() if row['classification'] in ('IPT', 'IET')}
        return detection, audit, records, failures

    def _component_conclusion(self, name, path, binding, audit, current, records, failures, *, dispatch):
        assignment = audit['result'][name]
        ids = set(assignment['task_ids'])
        packets = [row for task, row in records.items() if task in ids]
        can_revise_instruction = bool(ids & failures)
        owner = dict(component=name, responsibility=COMPONENTS[name],
                     current=current[name]['instruction'], audit=assignment, trajectories=packets,
                     instruction_revision_eligible=can_revise_instruction)
        if name == 'memory':
            current_threshold = current[name][NORMAL_THRESHOLD]
            owner['current_normal_confidence_threshold'] = current_threshold
            owner['threshold_revision_eligible'] = (
                _admission_evidence(records, ids, current_threshold)
                and _memory_cv_eligible(records, current_threshold)
            )
        named = self.progress is not None
        role_id = self._role_slot(binding, name) if named else digest([binding, name])
        unit = path / 'components' / name
        component_binding = dict(binding, audit=audit['identity'], component=name)

        def validate(value):
            return _proposal(value, name, current[name], ids, failures, records)

        def propose():
            if not dispatch:
                return self._missing(f'{name} proposal')
            prompt = self.constraints['maintainer']
            if name == 'memory':
                prompt += '\n\n' + self.constraints['maintainer_memory']
            try:
                return _role(self.client_factory, self.authority, 'maintainer/' + name, role_id, owner, prompt,
                             validate, named=named, fixed_decision=self.detector_consensus,
                             constraints=self.constraints)
            except RoleContractError as exc:
                result = dict(component=name, instruction=None, reason='The host rejected both maintainer submissions.',
                              task_ids=[], status='contract_rejected', rejection=dict(attempts=exc.attempts))
                if name == 'memory':
                    result[NORMAL_THRESHOLD] = None
                return result

        proposal = self._receipt(unit / 'proposal.json', component_binding, propose)
        item = proposal['result']
        if not named:
            _checked_conclusion(item, validate, name, self.authority, role_id)

        def review():
            if not dispatch:
                return self._missing(f'{name} independent review')
            packet = dict(owner, proposal=item, proposal_identity=proposal['identity'])
            prompt = self.constraints['review']
            return _role(self.client_factory, self.authority, 'reviewer/' + name, role_id,
                packet, prompt, _review, named=named, fixed_decision=self.detector_consensus,
                constraints=self.constraints)

        critique = self._receipt(unit / 'review.json', dict(component_binding, proposal=proposal['identity']),
                                  review)
        _review(critique['result'])
        summary = _component_summary(proposal, critique)
        conclusion = dict(component=name, decision=summary['decision'],
                          audit=dict(assignment, identity=audit['identity']),
                          proposal=dict(item, identity=proposal['identity']),
                          review=dict(critique['result'], identity=critique['identity']))
        return summary, conclusion

    def dispatch(self, state):
        path = self._path(state)
        binding = self._binding(state)
        detection, audit, records, failures = self._audited_group(path, binding)
        current = self._version(state)['components']

        def maintain(name):
            summary, _ = self._component_conclusion(name, path, binding, audit, current, records, failures,
                                                    dispatch=True)
            return summary

        def collect():
            with ThreadPoolExecutor(max_workers=self.maintainer_workers) as workers:
                jobs = [workers.submit(copy_context().run, maintain, name) for name in COMPONENTS]
                return [job.result() for job in jobs]
        self._receipt(path / 'maintenance.json', dict(binding, audit=audit['identity']), collect)
        self._phase('integrate')
        return {}

    def integrate(self, state):
        return self._integrate(state, restore=False)

    def _integrate(self, state, *, restore):
        path = self._path(state)
        named = self.progress is not None
        commit_path = path / 'commit.json'
        if named and commit_path.is_file():
            return self._advance(state, read_json(commit_path)['result'])
        binding = self._binding(state)
        detection, audit, records, failures = self._audited_group(path, binding)
        maintenance = self._receipt(path / 'maintenance.json', dict(binding, audit=audit['identity']),
                                     lambda: self._missing('maintenance'))
        current = self._version(state)
        checked = [
            self._component_conclusion(name, path, binding, audit, current['components'], records, failures,
                                       dispatch=False)
            for name in COMPONENTS
        ]
        summary, conclusions = map(list, zip(*checked))
        if not named and maintenance['result'] != summary:
            raise FrozenCodeChanged('Maintenance summary differs from the nine checked reviewer receipts')
        approved = {item['component']: item for item in summary if item['decision'] == 'approved'}

        def select():
            if restore:
                return self._missing('integration')
            task_id = self._role_slot(state, 'integrate') if named else digest(binding)
            return _role(self.client_factory, self.authority, 'integrate', task_id,
                dict(current=current['components'], approved=approved, conclusions=conclusions),
                self.constraints['integrate'], lambda value: _integration(value, approved), named=named,
                fixed_decision=self.detector_consensus, constraints=self.constraints)

        outcome = self._receipt(path / 'integration.json', dict(binding, maintenance=maintenance['identity']),
                                 select)
        adopted = _integration(outcome['result'], approved)['adopt']
        updated = current
        current_threshold = current['components']['memory'][NORMAL_THRESHOLD]
        next_threshold = current_threshold
        if adopted:
            guidance = {name: row['instruction'] for name, row in current['components'].items()}
            for name in adopted:
                text = approved[name]['instruction']
                if text is not None:
                    guidance[name] = text
            if 'memory' in adopted and approved['memory'][NORMAL_THRESHOLD] is not None:
                next_threshold = approved['memory'][NORMAL_THRESHOLD]
            if named:
                updated = publish_experiment_policy(
                    self.root, f'group-{state["group"] + 1:04d}', current, guidance, next_threshold)
            else:
                updated = version(guidance, current['identity'], outcome['identity'],
                                  normal_confidence_threshold=next_threshold)
        if named:
            active_next = updated['identity']
            labels = updated['component_versions']
        elif restore:
            snapshot = self.version_store / (updated['identity'] + '.json')
        else:
            snapshot = save_version(self.version_store, updated)
        if not named:
            active_next = snapshot.stem
            labels = component_versions(snapshot)
        result = dict(active_next=active_next, adopted=adopted, component_versions=labels,
                      dispositions=_dispositions(summary, adopted, current_threshold, next_threshold))
        commit = self._receipt(commit_path, dict(binding, integration=outcome['identity']),
                                lambda: self._missing('commit') if restore else result)
        if not named and commit['result'] != result:
            raise FrozenCodeChanged('Commit differs from the checked final Evolution decision')
        return self._advance(state, result)

    def _advance(self, state, result):
        next_state = dict(group=state['group'] + 1, policy=result['active_next'])
        if self.progress is not None:
            phase = 'finalize' if next_state['group'] == len(self.groups) else 'detect'
            self.progress.update(**next_state, phase=phase, versions=result['component_versions'])
        return next_state

    def _restore(self, initial):
        state = dict(group=0, policy=initial)
        commits = set((self.root / 'iterations').glob('*/commit.json'))
        while state['group'] < len(self.groups):
            path = self._path(state) / 'commit.json'
            if path not in commits:
                break
            state = self._integrate(state, restore=True)
            commits.remove(path)
        if commits:
            raise FrozenCodeChanged('Evolution commits must form a contiguous prefix of the sealed groups')
        return state

    def run(self, initial):
        phase = 'detect'
        if self.progress is None:
            state = self._restore(initial)
        else:
            state = dict(group=self.progress.state.get('group', 0),
                         policy=self.progress.state.get('policy', initial))
            phase = self.progress.state.get('phase', phase)
            commit = self._path(state) / 'commit.json'
            if commit.is_file():
                state = self._advance(state, read_json(commit)['result'])
                phase = self.progress.state['phase']
        remaining = len(self.groups) - state['group']
        if not remaining:
            return state
        graph = StateGraph(State)
        for name in ('detect', 'audit', 'dispatch', 'integrate'):
            graph.add_node(name, getattr(self, name))
        graph.add_conditional_edges(START, lambda _: phase, ['detect', 'audit', 'dispatch', 'integrate'])
        graph.add_edge('detect', 'audit')
        graph.add_edge('audit', 'dispatch')
        graph.add_edge('dispatch', 'integrate')
        graph.add_conditional_edges('integrate',
            lambda state: END if state['group'] == len(self.groups) else 'detect', [END, 'detect'])
        return graph.compile().invoke(state, config=dict(recursion_limit=4 * remaining + 4))
