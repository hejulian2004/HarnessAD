from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import re

from harnessad.core.common import FrozenCodeChanged, digest, immutable_json, write_json
from harnessad.core.execution_events import execution_events
from harnessad.inspection.decision import delivered_image_ids
from harnessad.inspection.routing import observed_usage

from .sources import (
    BUDGET_REASONS, DECISION_EVIDENCE_NAME, DECISION_EVIDENCE_PROTOCOL, DETECTOR_EVENTS,
    EXPORT_NAME, SCORE_FACTS_NAME, SCORE_FACTS_PROTOCOL, SUMMARY_FILES, _file_ref,
    _historical_execution, _signature, episode_event_ref,
)

def _subject(value):
    return value if isinstance(value, str) and re.fullmatch(r'[A-Za-z0-9_.:/-]{1,128}', value) else None

class TraceObservations:
    def __init__(self, identity):
        self.task_id = identity['sample_id']
        self.episode_identity = digest(identity)
        self.requests, self.responses = set(), set()
        self.request_images = {}
        self.score_facts = []
        self.tools = Counter()
        self.errors, self.rejections, self.repeated = 0, 0, 0
        self.actions = set()
        self.detector_rows = []
        self.selections = Counter()
        self.signals = {}
        self.accepted, self.terminal, self.fallback = None, None, None
        self.reference_plan, self.reference_build = None, None

    def _signal(self, kind, reference, subject=None, *, root=None, resources=(), count=1):
        subject = _subject(subject)
        key = (kind, subject or '')
        value = self.signals.setdefault(key, dict(kind=kind, count=0, refs=[]))
        if subject:
            value['subject'] = subject
        value['count'] += count
        if len(value['refs']) < 3 and reference not in value['refs']:
            value['refs'].append(reference)
        if root is not None:
            views = value.setdefault('views', [])
            row = dict(root_image_id=root, resource_ids=list(resources), source_ref=reference)
            if len(views) < 3 and row not in views:
                views.append(row)

    def observe(self, event, payload=None):
        kind, value = event['kind'], event['value']
        reference = lambda: episode_event_ref(self.task_id, self.episode_identity, event, payload)
        if kind in DETECTOR_EVENTS:
            self.detector_rows.append((kind, value))
        if kind == 'model_request':
            self.requests.add(value['request_id'])
            self.request_images[value['request_id']] = delivered_image_ids(value)
            if (value.get('context_manifest') or {}).get('compacted') is True:
                self._signal('context_compacted', reference())
        elif kind == 'model_response':
            self.responses.add(value['request_id'])
            response = value.get('response', {})
            choice = next(iter(response.get('choices') or ()), {})
            if choice.get('finish_reason') == 'length':
                self._signal('context_truncated', reference())
        elif kind == 'tool_result':
            action, result = value['action'], value['result']
            tool = _subject(action['name']) or 'unregistered'
            self.tools[tool] += 1
            arguments = action.get('arguments')
            try:
                signature = digest([action['name'], json.loads(arguments)])
            except (TypeError, ValueError):
                signature = digest([action['name'], arguments])
            if signature in self.actions:
                self.repeated += 1
                self._signal('repeated_action', reference(), tool)
            self.actions.add(signature)
            if result.get('status') == 'error':
                self.errors += 1
                self._signal('tool_error', reference(), tool)
                if value.get('parameter_rejection') is True:
                    self.rejections += 1
                    self._signal('parameter_rejection', reference(), tool)
                if result.get('code') in BUDGET_REASONS:
                    self._signal('budget_exhausted', reference(), tool)
            if tool == 'detect' and result.get('scope') == 'all_original_views':
                for view in result['views']:
                    if view.get('status') == 'unavailable':
                        self._signal('detector_unavailable', reference(), view.get('model_id'))
            if tool == 'select_memory_category' and result.get('status') == 'ok':
                category = (result.get('category') or {}).get('id')
                for root, availability in result.get('dino_availability', {}).items():
                    if (availability.get('available') is False and availability.get('category_id') == category
                            and availability.get('identity') == digest({k:v for k,v in availability.items() if k!='identity'})):
                        self._signal('reference_unavailable', reference(), category, root=root)
                        self._signal('detector_unavailable', reference(), availability.get('dino_model_id'), root=root)
                if result.get('dino_status') == 'no_independent_references':
                    self._signal('reference_unavailable', reference(), category)
        elif kind == 'detector_selection':
            self.selections[value['model_id']] += 1
        elif kind == 'detector_observation':
            if value['status'] == 'error':
                self._signal('detector_failure', reference(), value['model_id'])
            elif value['status'] == 'ok':
                fact = value.get('score_fact')
                if not isinstance(fact, dict):
                    raise FrozenCodeChanged('Successful detector observation lacks its score fact')
                self.score_facts.append(dict(fact, source_ref=reference(),
                                             reference_query=deepcopy(value.get('reference_query'))))
                if fact['classification'] == 'uncalibrated':
                    self._signal('uncalibrated_observation', reference(), fact['family'],
                        root=fact['root_image_id'], resources=[fact['overlay_id']])
        elif kind == 'accepted_final':
            if self.accepted is not None:
                raise FrozenCodeChanged('Detection has multiple committed final judgments')
            self.accepted = dict(ref=reference(), identity=value['final_identity'], final=value['final'],
                policy_identity=value.get('decision_policy_identity'), evidence_policy_identity=value.get('evidence_policy_identity'))
            self.fallback = value.get('rgb_fallback')
            decision = value['final'].get('decision_receipt') or {}
            if self.fallback:
                for root in decision.get('fallback_views') or [None]:
                    self._signal('detector_fallback', reference(), root=root)
            maps = {row['heatmap_id']:row for row in decision.get('maps', ())}
            for row in decision.get('maps', ()):
                if row.get('review') and not row['review']['accepted']:
                    self._signal('heatmap_rejection', reference(), row['family'],
                        root=row['root_image_id'], resources=[row['overlay_id']])
            for view in decision.get('views', ()):
                root = view['root_image_id']
                if view['full_image_conflict']:
                    overlays = {}
                    for row in maps.values():
                        if (row['root_image_id'] == root and row['input_scope'] == 'full_image'
                                and row['classification'] in ('normal', 'anomalous')
                                and (row['review'] or {}).get('accepted') is True):
                            overlays.setdefault(row['classification'], row['overlay_id'])
                    self._signal('calibrated_conflict', reference(), root=root, resources=overlays.values())
                if view['crop_heatmap_ids']:
                    self._signal('crop_reinspection', reference(), root=root,
                        resources=[maps[key]['overlay_id'] for key in view['crop_heatmap_ids']])
        elif kind == 'reference_build_planned':
            if self.reference_plan is not None:
                raise FrozenCodeChanged('Detection has multiple reference build plans')
            self.reference_plan = value['plan']
        elif kind == 'reference_build_completed':
            if self.reference_plan is None or self.reference_build is not None or value['plan'] != self.reference_plan:
                raise FrozenCodeChanged('Reference publication lost its unique plan or completion event')
            self.reference_build = value['receipt']
            if len(value['no_safe_patch_roots']) != value['no_safe_patches']:
                raise FrozenCodeChanged('Reference build no-safe-patch views changed')
            for root in value['no_safe_patch_roots']:
                self._signal('reference_no_safe_patch', reference(), root=root)
            for signal, field in (('reference_features_new','new_features'),
                                  ('reference_features_reused','reused_features')):
                if value.get(field):
                    self._signal(signal, reference(), count=value[field])
            mode = value.get('category_mode')
            if mode in ('create', 'reuse'):
                self._signal('reference_category_'+mode, reference())
        elif kind == 'failure':
            self.terminal = dict(reason=value.get('error'), ref=reference())
            self._signal('execution_failure', reference())
            if value.get('context_overflow'):
                self._signal('context_overflow', reference())
        elif kind == 'detection_terminated':
            self.terminal = dict(reason=value['reason'], ref=reference())
            if value['reason'] in BUDGET_REASONS:
                self._signal('budget_exhausted', reference())
        elif kind == 'empty_model_response':
            self._signal('empty_response', reference())
        elif kind == 'direct_submission_rejected':
            self.rejections += 1
            self._signal('parameter_rejection', reference(), 'submit_inspection')

    def export(self, folder, resources, events_sha, *, roots, recovery_origin=None):
        receipts = execution_events(folder)
        references = [
            dict(kind='execution_receipt', task_id=self.task_id, episode_identity=self.episode_identity,
                 event_kind='detector_execution', path=str(Path(r['receipt_ref']['path']).relative_to(folder)),
                 sha256=r['receipt_ref']['sha256'])
            for r in receipts
        ]
        history, inherited = (None, ()) if recovery_origin is None else _historical_execution(
            folder, self.task_id, self.episode_identity, recovery_origin)
        usage = observed_usage(self.detector_rows, receipts, historical_receipts=inherited)
        by_model = {}
        for model, selected in self.selections.items():
            by_model[model] = dict(selected=selected, succeeded=0, failed=0, unfinished=0)
        for call in usage['calls']:
            counts = by_model.setdefault(call['model_id'], dict(selected=0, succeeded=0, failed=0, unfinished=0))
            status = {'ok': 'succeeded', 'error': 'failed', 'unfinished': 'unfinished'}[call['status']]
            counts[status] += 1
        detectors = {key: sum(row[key] for row in by_model.values())
                     for key in ('selected', 'succeeded', 'failed', 'unfinished')}
        detectors.update(by_model=by_model, fallback=self.fallback)
        refs = self._write_evidence(folder)
        from harnessad.core.json_store import JsonStore
        names = [str(path.relative_to(folder)) for path in JsonStore(folder/'episode.json', readonly=True).files()]
        names += ['events.jsonl', 'resources.json', 'resource_layout.json', 'identity.json']
        source=dict(execution_root=str(folder),episode_file='episode.json',events=dict(path='events.jsonl',sha256=events_sha),
                    execution_receipts=references)
        if history is not None:
            source['historical_execution'] = history
            names.append(history['origin']['path'])
            detectors['executions'] = dict(historical=len(inherited), native=len(receipts))
        names.extend(reference['path'] for reference in refs.values() if reference is not None)
        aliases = None
        if (folder / 'resource_aliases.json').exists():
            names.append('resource_aliases.json')
            aliases = _file_ref(folder, 'resource_aliases.json')
        material = dict(task_id=self.task_id, episode_identity=self.episode_identity,
            model=dict(prepared=len(self.requests), responded=len(self.responses)),
            tools=dict(calls=sum(self.tools.values()), by_tool=dict(self.tools), errors=self.errors,
                       parameter_rejections=self.rejections, repeated=self.repeated),
            detectors=detectors, detector_usage=usage, accepted=self.accepted, termination=self.terminal,
            signals=[self.signals[key] for key in sorted(self.signals)],
            resources=dict(images=sum(row['kind'] == 'image' for row in resources), roots=roots,
                manifest=_file_ref(folder, 'resources.json'), layout=_file_ref(folder, 'resource_layout.json'),
                aliases=aliases),
            source=source,
            file_signatures={name:_signature(folder / name) for name in names}, **refs)
        write_json(folder / EXPORT_NAME, dict(material, identity=digest(material)))

    def _write_evidence(self, folder):
        visible = set().union(*(self.request_images.get(key, ()) for key in self.responses))
        refs = dict.fromkeys(SUMMARY_FILES)
        accepted = self.accepted
        decision = accepted['final'].get('decision_receipt') if accepted else None
        reviews = {row['heatmap_id']:row['review'] for row in decision.get('maps', ())} if decision else {}
        rows = []
        for source in self.score_facts:
            review = reviews.get(source['heatmap_id'])
            rows.append(dict(source, delivered_to_model=source['root_image_id'] in visible and source['overlay_id'] in visible,
                             accepted_review=review['accepted'] if review else None))
        facts = dict(protocol=SCORE_FACTS_PROTOCOL, task_id=self.task_id, episode_identity=self.episode_identity, rows=rows)
        write_json(folder/SCORE_FACTS_NAME, dict(facts, identity=digest(facts)))
        refs['score_facts'] = dict(_file_ref(folder, SCORE_FACTS_NAME), count=len(rows))
        if accepted:
            if decision is None:
                decision = dict(protocol='decision_evidence_v1', policy_identity=accepted['policy_identity'],
                    evidence_policy_identity=accepted['evidence_policy_identity'], category_id=None,
                    views=[], maps=rows, rgb_fallback=False)
            body = dict(protocol=DECISION_EVIDENCE_PROTOCOL, task_id=self.task_id, episode_identity=self.episode_identity,
                accepted_final=accepted['ref'], final_identity=accepted['identity'], decision=decision)
            immutable_json(folder/DECISION_EVIDENCE_NAME, dict(body, identity=digest(body)))
            refs['decision_evidence'] = _file_ref(folder, DECISION_EVIDENCE_NAME)
        for key, checkpoint in (('reference_build_plan', self.reference_plan), ('reference_build', self.reference_build)):
            if checkpoint is not None:
                name = SUMMARY_FILES[key]
                if not (folder/name).is_file():
                    raise FrozenCodeChanged('Detection lost its checkpointed reference construction evidence')
                reference = _file_ref(folder, name)
                if any(checkpoint.get(field) != value for field, value in reference.items()):
                    raise FrozenCodeChanged('Detection reference construction evidence changed after checkpoint')
                refs[key] = reference
        return refs
