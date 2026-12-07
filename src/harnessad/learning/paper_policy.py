from contextlib import contextmanager
import re
from pathlib import Path

from harnessad.core.common import FrozenCodeChanged, contained, digest, immutable_json, read_json, sha, write_json
from harnessad.core.prompt_language import english
from harnessad.layout import PACKAGE_ROOT

COMPONENTS = {
    'system': 'General task responsibilities and final response obligations.',
    'skills': 'Reusable visual inspection techniques and supporting knowledge.',
    'memory': 'How to use visual memory and set the DINO reference admission confidence threshold.',
    'decision': 'How to combine observed evidence and resolve detector disagreement.',
    'routing': 'How to choose among the registered tools and detector families.',
    'execution': 'How to execute, verify and handle failures of registered tools.',
    'loop': 'When to gather more evidence, recover a tool operation, or terminate.',
    'context': 'How to retain and retrieve relevant evidence in the task context.',
    'tools': 'Usage guidance for the fixed tool schemas and implementations.',
}
POLICIES = PACKAGE_ROOT / 'policies'
INITIAL = read_json(POLICIES / 'initial_components.json')
FINAL_POLICY_PROTOCOL = 'harnessad_final_policy_v2'
COMPONENT_PROTOCOL = 'harnessad_component_version_v1'
SELECTION_PROTOCOL = 'harnessad_component_selection_v1'
IDENTITY = re.compile(r'[0-9a-f]{64}')
LABEL = re.compile(r'v[1-9][0-9]*')
EXPERIMENT_SELECTION = 'harnessad_experiment_components_v1'
EXPERIMENT_FINAL = 'harnessad_experiment_final_policy_v1'
CATALOG_PROTOCOL = 'harnessad_component_catalog_v2'

def baseline():
    files = {path.name: sha(path) for path in sorted((POLICIES / 'paper').iterdir()) if path.is_file()}
    files['initial_components.json'] = sha(POLICIES / 'initial_components.json')
    return digest(files)

def instruction(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 12000:
        raise ValueError('A component instruction must be nonempty text of at most 12000 characters')
    return english(value.strip())

def version(guidance, parent=None, evidence=None, *, normal_confidence_threshold, threshold_profiles=None):
    from harnessad.models.visual_memory import confidence

    threshold = confidence(normal_confidence_threshold)
    if set(guidance) != set(COMPONENTS):
        raise ValueError('A version requires all nine instruction slots')
    instructions = {name: instruction(guidance[name]) for name in COMPONENTS}
    seed = {path.name: sha(path) for path in sorted((POLICIES / 'paper').iterdir()) if path.is_file()}
    components = {name: dict(instruction=text, identity=digest([name, text]))
                  for name, text in instructions.items()}
    components['memory'].update(normal_confidence_threshold=threshold,
                                identity=digest(['memory', instructions['memory'], threshold]))
    if threshold_profiles is not None:
        profiles = _decision_profiles(threshold_profiles)
        components['decision'].update(threshold_profiles=profiles,
                                      identity=digest(['decision', instructions['decision'], profiles]))
    body = dict(protocol='harnessad_nine_components_v2', base_policy=baseline(), paper_seed=digest(seed),
                parent=parent, components=components, evidence=evidence)
    return dict(body, identity=digest(body))

def _checked_version(value):
    try:
        components = value['components']
        rebuilt = version({name: item['instruction'] for name, item in components.items()},
                          value['parent'], value['evidence'],
                          normal_confidence_threshold=components['memory']['normal_confidence_threshold'],
                          threshold_profiles=components['decision'].get('threshold_profiles'))
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise FrozenCodeChanged('Invalid nine-component version') from exc
    if value != rebuilt:
        raise FrozenCodeChanged('Component version or its baseline changed')
    return value

def _version_number(label):
    if not isinstance(label, str) or not LABEL.fullmatch(label):
        raise ValueError(f'Invalid component version {label!r}; use v1, v2, …')
    return int(label[1:])

def _component_record(name, label, parent, settings):
    body = dict(protocol=COMPONENT_PROTOCOL, component=name, version=label, parent=parent, settings=settings)
    return dict(body, identity=digest(body))

def _read_component(root, name, label):
    number = _version_number(label)
    path = root / name / (label + '.json')
    try:
        item = read_json(path)
        parent = item['parent']
        if parent is not None and _version_number(parent) >= number:
            raise ValueError('A parent must precede its component version')
        rebuilt = _component_record(name, label, parent, item['settings'])
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise FrozenCodeChanged(f'Invalid {name}/{label}.json') from exc
    if item != rebuilt:
        raise FrozenCodeChanged(f'Component file changed: {name}/{label}.json')
    return item

def _selection(value, records):
    body = dict(protocol=SELECTION_PROTOCOL, version=value,
                component_versions={name: row['version'] for name, row in records.items()},
                component_identities={name: row['identity'] for name, row in records.items()})
    return dict(body, identity=digest(body))

def _read_selection(path):
    path = Path(path)
    item = read_json(path)
    try:
        value = _checked_version(item['version'])
        labels = item['component_versions']
        if set(labels) != set(COMPONENTS):
            raise ValueError('A selection requires all nine component versions')
        records = {name: _read_component(path.parent, name, labels[name]) for name in COMPONENTS}
    except (KeyError, TypeError, ValueError) as exc:
        raise FrozenCodeChanged(f'Invalid component selection: {path.name}') from exc
    if (path.name != value['identity'] + '.json' or item != _selection(value, records)
            or value['components'] != {name: row['settings'] for name, row in records.items()}):
        raise FrozenCodeChanged(f'Component selection changed: {path.name}')
    return item

def read_version(path):
    return _read_selection(path)['version']

def component_versions(path):
    return _read_selection(path)['component_versions']

@contextmanager
def _version_store_lock(root):
    import fcntl

    root.mkdir(parents=True, exist_ok=True)
    with (root / '.versions.lock').open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)

def _published(root):
    snapshots = {}
    labels = {name: set() for name in COMPONENTS}
    for path in sorted(root.glob('*.json')):
        if not IDENTITY.fullmatch(path.stem):
            continue
        selection = _read_selection(path)['component_versions']
        snapshots.setdefault(tuple(selection[name] for name in COMPONENTS), path)
        for name, label in selection.items():
            labels[name].add(label)
    return snapshots, labels

def select_version(root, overrides=None):
    root = Path(root).resolve()
    overrides = overrides or {}
    for name, label in overrides.items():
        if name not in COMPONENTS:
            raise ValueError(f'Unknown Detection component {name!r}')
        _version_number(label)
    with _version_store_lock(root):
        snapshots, labels = _published(root)
        if not snapshots and not overrides:
            return None
        selected = {}
        for name, label in overrides.items():
            if label not in labels[name]:
                raise ValueError(f'No published version {name}/{label}.json')
            selected[name] = label
        for name in COMPONENTS.keys() - selected.keys():
            selected[name] = max(labels[name], key=_version_number)
        existing = snapshots.get(tuple(selected[name] for name in COMPONENTS))
        if existing is not None:
            return existing

        records = {name: _read_component(root, name, label) for name, label in selected.items()}
        settings = {name: row['settings'] for name, row in records.items()}
        combined = version({name: row['instruction'] for name, row in settings.items()},
                           evidence=digest([SELECTION_PROTOCOL, selected]),
                           normal_confidence_threshold=settings['memory']['normal_confidence_threshold'],
                           threshold_profiles=settings['decision'].get('threshold_profiles'))
        path = root / (combined['identity'] + '.json')
        immutable_json(path, _selection(combined, records))
        return path

def _next_component(root, name, settings, parent, published):
    folder = root / name
    paths = sorted((path for path in folder.glob('v*.json') if LABEL.fullmatch(path.stem)),
                   key=lambda path: _version_number(path.stem))
    last_published = max((_version_number(label) for label in published), default=0)
    for path in paths:
        label = path.stem
        if _version_number(label) > last_published:
            candidate = _read_component(root, name, label)
            if candidate == _component_record(name, label, parent, settings):
                return candidate
    number = _version_number(paths[-1].stem) + 1 if paths else 1
    label = f'v{number}'
    record = _component_record(name, label, parent, settings)
    immutable_json(folder / (label + '.json'), record)
    return record

def save_version(root, value):
    root = Path(root).resolve()
    value = _checked_version(value)
    path = root / (value['identity'] + '.json')
    with _version_store_lock(root):
        if path.exists():
            if read_version(path) != value:
                raise FrozenCodeChanged('Version identity collision')
            return path

        snapshots, published = _published(root)
        parent = None
        if snapshots:
            parent_identity = value['parent']
            if not isinstance(parent_identity, str) or not IDENTITY.fullmatch(parent_identity):
                raise FrozenCodeChanged('The version store is already initialized')
            parent_path = root / (parent_identity + '.json')
            if not parent_path.is_file():
                raise FrozenCodeChanged('The parent component selection is missing from this version store')
            parent = _read_selection(parent_path)
            if value['components'] == parent['version']['components']:
                return parent_path
        records = {}
        for name, settings in value['components'].items():
            previous_label = parent['component_versions'][name] if parent is not None else None
            if parent is not None and settings == parent['version']['components'][name]:
                records[name] = _read_component(root, name, previous_label)
            else:
                records[name] = _next_component(root, name, settings, previous_label, published[name])
        immutable_json(path, _selection(value, records))
    return path

def _final_policy(active, run, completed_groups, final_commit):
    if (type(completed_groups) is not int or completed_groups < 1
            or any(not isinstance(identity, str) or not IDENTITY.fullmatch(identity)
                   for identity in (run, final_commit))):
        raise FrozenCodeChanged('Invalid final policy provenance')
    body = dict(protocol=FINAL_POLICY_PROTOCOL, run=run, completed_groups=completed_groups,
                final_commit=final_commit, version=_checked_version(active))
    return dict(body, identity=digest(body))

def read_final_policy(path):
    value = read_json(path)
    if not isinstance(value, dict) or value.get('protocol') != FINAL_POLICY_PROTOCOL:
        raise ValueError('Evaluation requires the final_policy.json exported by a completed evolve run')
    try:
        rebuilt = _final_policy(value['version'], value['run'], value['completed_groups'], value['final_commit'])
    except KeyError as exc:
        raise FrozenCodeChanged('Missing final policy provenance') from exc
    if value != rebuilt:
        raise FrozenCodeChanged('Final policy contents or provenance changed')
    return value

def export_final_policy(root, run, expected_groups, active, *, versions=None):
    completed_groups = active['group']
    if not 0 < completed_groups == expected_groups:
        raise FrozenCodeChanged('Evolution has not completed the full scope')
    commit = read_json(root / 'iterations' / f'{completed_groups:04d}' / 'commit.json')
    if not isinstance(commit, dict) or set(commit) != {'binding', 'result', 'identity'}:
        raise FrozenCodeChanged('Invalid closing Evolution commit')
    body = {key: commit[key] for key in ('binding', 'result')}
    binding, result = commit['binding'], commit['result']
    if (not isinstance(binding, dict) or not isinstance(result, dict) or commit['identity'] != digest(body)
            or binding.get('run') != run or binding.get('group') != completed_groups - 1
            or result.get('active_next') != active['policy']):
        raise FrozenCodeChanged('Final version differs from the completed Evolution commit')
    versions = root / 'versions' if versions is None else Path(versions)
    selection = _read_selection(versions / (active['policy'] + '.json'))
    if result.get('component_versions') != selection['component_versions']:
        raise FrozenCodeChanged('Final component selection differs from the completed Evolution commit')
    final = _final_policy(selection['version'], run, completed_groups, commit['identity'])
    immutable_json(root / 'final_policy.json', final)
    return final

def for_detection(config, value):
    components = value['components']
    memory = dict(config['paper_memory'],
                  normal_confidence_threshold=components['memory']['normal_confidence_threshold'])
    effective = dict(config, policy_dir=str(POLICIES / 'paper'), paper_memory=memory,
                     _paper_component_guidance={name: row['instruction'] for name, row in components.items()},
                     _paper_policy_identity=value['identity'])
    if 'threshold_profiles' in components['decision']:
        effective['_paper_threshold_profiles'] = components['decision']['threshold_profiles']
    return effective

def _managed_catalog(store_dir, *, expected_scope=None):
    store_dir = Path(store_dir)
    path = store_dir / 'catalog.json'
    if not path.is_file():
        return dict(protocol=CATALOG_PROTOCOL, scope=expected_scope or 'experiment',
                    components={name: {} for name in COMPONENTS}, publications={})
    value = read_json(path)
    if (not isinstance(value, dict)
            or value.get('protocol') != CATALOG_PROTOCOL
            or (expected_scope is not None and value.get('scope') != expected_scope)
            or not isinstance(value.get('components'), dict)
            or set(value['components']) != set(COMPONENTS)
            or not isinstance(value.get('publications'), dict)):
        raise ValueError(
            f'Unsupported or legacy component catalog format in {path}; '
            f'{CATALOG_PROTOCOL} (scope={expected_scope or "any"}) is required'
        )
    scope = value.get('scope')
    for name, entries in value['components'].items():
        if not isinstance(entries, dict):
            raise ValueError(f'Invalid catalog component index for {name} in {path}')
        for label, rel in entries.items():
            _version_number(label)
            if not isinstance(rel, str) or Path(rel).is_absolute():
                raise ValueError(f'Invalid component entry path for {name}/{label} in {path}')
            contained(store_dir, rel)
            expected_prefix = f'authored/{name}/' if scope == 'authored' else f'{name}/'
            if not rel.startswith(expected_prefix):
                raise ValueError(
                    f'Catalog entry {rel!r} in {path} does not match {CATALOG_PROTOCOL} {scope} layout'
                )
    return value

def _decision_profiles(profiles):
    from harnessad.inspection.decision import profile_key, validate_profile

    if not isinstance(profiles, dict):
        raise ValueError('Decision threshold profiles must be an object')
    result = {}
    for key, profile in profiles.items():
        validate_profile(profile)
        if profile['input_scope'] != 'full_image' or key != profile_key(profile):
            raise ValueError('Each Decision profile must identify an exact full-image score binding')
        result[key] = dict(profile)
    return result

def _component_settings(name, settings):
    result = dict(instruction=instruction(settings['instruction']))
    if name == 'memory':
        from harnessad.models.visual_memory import confidence

        result['normal_confidence_threshold'] = confidence(settings['normal_confidence_threshold'])
    if name == 'decision' and 'threshold_profiles' in settings:
        result['threshold_profiles'] = _decision_profiles(settings['threshold_profiles'])
    return result

def _default_component_settings(name, threshold):
    settings = dict(instruction=INITIAL[name])
    if name == 'memory':
        settings['normal_confidence_threshold'] = threshold
    return _component_settings(name, settings)

def _managed_snapshot(slot, labels, components, *, source_policy=None):
    result = dict(protocol=EXPERIMENT_SELECTION, identity=slot, component_versions=labels,
                  components={name: _component_settings(name, components[name]) for name in COMPONENTS})
    if source_policy is not None:
        result['source_policy'] = source_policy
    return result

def read_experiment_policy(path, *, final=False):
    resolved = Path(path).resolve() if isinstance(path, (str, Path)) else None
    value = read_json(path)
    if not isinstance(value, dict):
        raise ValueError('A component snapshot must be a JSON object')
    protocol = value.get('protocol')
    if protocol == EXPERIMENT_FINAL:
        if value.get('status') != 'complete':
            raise ValueError('The named Evolution experiment has no completed policy')
        snapshot = dict(value['version'])
        prior_source = snapshot.get('source_policy')
        direct_source = dict(
            protocol=EXPERIMENT_FINAL,
            path=str(resolved) if resolved is not None else None,
            experiment=value.get('experiment'),
            completed_groups=value.get('completed_groups'),
            slot=snapshot.get('identity'),
            component_versions=snapshot.get('component_versions'),
        )
        if prior_source is not None:
            direct_source['ancestor_policy'] = prior_source
        snapshot['source_policy'] = direct_source
        value = snapshot
    elif protocol == FINAL_POLICY_PROTOCOL:
        raise ValueError(
            f'Unsupported final policy protocol {protocol}. '
            f'Use {EXPERIMENT_FINAL} from a completed named Evolution experiment.'
        )
    elif final:
        raise ValueError('Evaluation requires final_policy.json from a completed Evolution experiment')
    if value.get('protocol') != EXPERIMENT_SELECTION:
        raise ValueError('Use a numbered component snapshot from a named experiment')
    return value

def _publish_numbered(store_dir, folder, catalog, publication, changed, *, parents=None, min_numbers=None):
    labels = catalog['publications'].get(publication) if publication else None
    if labels is not None:
        return labels
    parents = parents or {}
    min_numbers = min_numbers or {}
    labels = {}
    for name, settings in changed.items():
        entries = catalog['components'][name]
        floor = max((_version_number(label) for label in entries), default=0)
        if name in min_numbers:
            floor = max(floor, min_numbers[name])
        label = f'v{floor + 1}'
        path = folder / name / f'{label}.json'
        record = dict(component=name, version=label, parent=parents.get(name),
                      settings=_component_settings(name, settings))
        write_json(path, record)
        entries[label] = path.relative_to(store_dir).as_posix()
        labels[name] = label
    if publication:
        catalog['publications'][publication] = labels
    write_json(Path(store_dir) / 'catalog.json', catalog)
    return labels

def _seed_experiment_catalog(folder, labels, components):
    catalog = _managed_catalog(folder, expected_scope='experiment')
    dirty = False
    for name in COMPONENTS:
        label = labels[name]
        entries = catalog['components'][name]
        rel = f'{name}/{label}.json'
        target = folder / rel
        if not target.is_file():
            write_json(target, dict(component=name, version=label, parent=None,
                                    settings=_component_settings(name, components[name])))
            dirty = True
        if entries.get(label) != rel:
            entries[label] = rel
            dirty = True
    if dirty or not (folder / 'catalog.json').is_file():
        write_json(folder / 'catalog.json', catalog)

def initial_experiment_policy(root, output, threshold, *, overrides=None, supplied=None, final=False,
                              threshold_profiles=None):
    root = Path(root)
    folder = Path(output) / 'versions'
    path = folder / 'initial.json'
    if path.is_file():
        return read_experiment_policy(path)
    overrides = overrides or {}
    if threshold_profiles and (supplied is not None or 'decision' in overrides):
        raise ValueError('Choose initial detector_thresholds or a selected Decision version')
    if supplied is not None:
        if overrides:
            raise ValueError('Choose a policy file or individual component versions')
        raw_supplied = read_json(supplied)
        raw_protocol = raw_supplied.get('protocol') if isinstance(raw_supplied, dict) else None
        policy = read_experiment_policy(supplied, final=final)
        if raw_protocol == EXPERIMENT_FINAL:
            source_info = policy['source_policy']
        else:
            source_info = dict(
                protocol=policy['protocol'],
                path=str(Path(supplied).resolve()),
                slot=policy['identity'],
                component_versions=policy['component_versions'],
            )
            if policy.get('source_policy') is not None:
                source_info['ancestor_policy'] = policy['source_policy']
        components = dict(policy['components'])
        if threshold_profiles is not None and 'threshold_profiles' not in components['decision']:
            components['decision'] = dict(components['decision'], threshold_profiles={})
        with _version_store_lock(folder):
            _seed_experiment_catalog(folder, policy['component_versions'], components)
            value = _managed_snapshot('initial', policy['component_versions'], components,
                                      source_policy=source_info)
            write_json(path, value)
        return value
    if final:
        raise ValueError('Evaluation requires final_policy.json from a completed Evolution experiment')
    if not isinstance(overrides, dict) or set(overrides) - COMPONENTS.keys():
        raise ValueError('Specify component_versions as component names mapped to vN labels')
    authored_root = root / 'versions'
    authored = (_managed_catalog(authored_root, expected_scope='authored')
                if (authored_root / 'catalog.json').is_file() else None)
    labels = {}
    components = {}
    for name in COMPONENTS:
        authored_entries = authored['components'].get(name, {}) if authored is not None else {}
        if name in overrides:
            label = overrides[name]
            _version_number(label)
            if label in authored_entries:
                settings = read_json(authored_root / authored_entries[label])['settings']
            elif not authored_entries and label == 'v1':
                settings = _default_component_settings(name, threshold)
            else:
                raise ValueError(f'No published version {name}/{label}.json')
        elif authored_entries:
            label = max(authored_entries, key=_version_number)
            settings = read_json(authored_root / authored_entries[label])['settings']
        else:
            label = 'v1'
            settings = _default_component_settings(name, threshold)
        if name == 'decision' and threshold_profiles is not None:
            if threshold_profiles and label in authored_entries and threshold_profiles != settings.get('threshold_profiles'):
                label = f'v{_version_number(label) + 1}'
            settings = dict(settings, threshold_profiles=threshold_profiles or settings.get('threshold_profiles', {}))
        labels[name] = label
        components[name] = _component_settings(name, settings)
    with _version_store_lock(folder):
        _seed_experiment_catalog(folder, labels, components)
        value = _managed_snapshot('initial', labels, components)
        write_json(path, value)
    return value

def publish_experiment_policy(output, slot, current, guidance, threshold, *, threshold_profiles=None):
    folder = Path(output) / 'versions'
    path = folder / f'{slot}.json'
    if path.is_file():
        return read_experiment_policy(path)
    components = {name: dict(instruction=text) for name, text in guidance.items()}
    components['memory']['normal_confidence_threshold'] = threshold
    if threshold_profiles is None:
        threshold_profiles = current['components']['decision'].get('threshold_profiles')
    if threshold_profiles is not None:
        components['decision']['threshold_profiles'] = threshold_profiles
    normalized = {name: _component_settings(name, settings) for name, settings in components.items()}
    changed = {name: settings for name, settings in normalized.items()
               if settings != current['components'][name]}
    labels = dict(current['component_versions'])
    if changed:
        with _version_store_lock(folder):
            _seed_experiment_catalog(folder, current['component_versions'], current['components'])
            catalog = _managed_catalog(folder, expected_scope='experiment')
            parents = {name: current['component_versions'][name] for name in changed}
            min_numbers = {name: _version_number(current['component_versions'][name]) for name in changed}
            labels.update(_publish_numbered(
                folder, folder, catalog, path.relative_to(folder).as_posix(), changed,
                parents=parents, min_numbers=min_numbers))
    value = _managed_snapshot(slot, labels, normalized, source_policy=current.get('source_policy'))
    write_json(path, value)
    return value

def initialize_authored_versions(root, threshold):
    folder = Path(root) / 'versions'
    with _version_store_lock(folder):
        catalog = _managed_catalog(folder, expected_scope='authored')
        missing = {name: _default_component_settings(name, threshold)
                   for name, entries in catalog['components'].items() if not entries}
        if missing:
            _publish_numbered(folder, folder / 'authored', catalog, None, missing)
        return {name: max(entries, key=_version_number) for name, entries in catalog['components'].items()}

def authored_version_settings(root, name, label=None):
    folder = Path(root) / 'versions'
    entries = _managed_catalog(folder, expected_scope='authored')['components'][name]
    if label is None:
        if not entries:
            raise ValueError('Run harnessad policy init or start a named experiment first')
        label = max(entries, key=_version_number)
    if label not in entries:
        raise ValueError(f'No published version {name}/{label}.json')
    return label, read_json(folder / entries[label])['settings']

def publish_authored_version(root, name, base, settings):
    folder = Path(root) / 'versions'
    with _version_store_lock(folder):
        catalog = _managed_catalog(folder, expected_scope='authored')
        entries = catalog['components'][name]
        if base not in entries:
            raise ValueError(f'No published version {name}/{base}.json')
        base_settings = read_json(folder / entries[base])['settings']
        settings = _component_settings(name, settings)
        label = base if base_settings == settings else _publish_numbered(
            folder, folder / 'authored', catalog, None, {name: settings},
            parents={name: base})[name]
        return label, folder / entries[label]
