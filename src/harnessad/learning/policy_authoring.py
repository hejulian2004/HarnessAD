from pathlib import Path

from harnessad.core.common import immutable_json, read_json
from harnessad.learning.paper_policy import (
    COMPONENTS, IDENTITY, INITIAL, authored_version_settings, component_versions, initialize_authored_versions,
    publish_authored_version, read_version, save_version, select_version, version,
)

DRAFT_PROTOCOL = 'harnessad_component_draft_v1'
EXPERIMENT_DRAFT = 'harnessad_experiment_component_draft_v1'

def version_overrides(items):
    overrides = {}
    for item in items:
        name, separator, label = item.partition('=')
        if not separator or name not in COMPONENTS or not label or name in overrides:
            raise ValueError('Use --component-version NAME=vN at most once per known component')
        overrides[name] = label
    return overrides

def _report(path, value):
    return dict(path=str(path.resolve()), identity=value['identity'], component_versions=component_versions(path))

def _init(args):
    value = version(INITIAL, normal_confidence_threshold=args.normal_confidence_threshold)
    return _report(save_version(args.versions, value), value)

def _editable(component, row):
    fields = dict(instruction=row['instruction'])
    if component == 'memory':
        fields['normal_confidence_threshold'] = row['normal_confidence_threshold']
    return fields

def _draft(args):
    path = select_version(args.versions, version_overrides(args.component_version))
    if path is None:
        raise ValueError('Initialize the component version directory before drafting an edit')
    value = read_version(path)
    component = args.component
    draft = dict(protocol=DRAFT_PROTOCOL, base=value['identity'], component=component,
                 **_editable(component, value['components'][component]))
    immutable_json(args.output, draft)
    return dict(path=str(Path(args.output).resolve()), component=component,
                version=component_versions(path)[component], base=value['identity'])

def _publish(args):
    draft = read_json(args.draft)
    if not isinstance(draft, dict) or draft.get('protocol') != DRAFT_PROTOCOL:
        raise ValueError('Use a component draft created by harnessad policy draft')
    component, base = draft.get('component'), draft.get('base')
    if (not isinstance(component, str) or component not in COMPONENTS
            or not isinstance(base, str) or not IDENTITY.fullmatch(base)):
        raise ValueError('Invalid draft component or base identity')
    base_path = Path(args.versions) / (base + '.json')
    current = read_version(base_path)
    editable = _editable(component, current['components'][component])
    if set(draft) != {'protocol', 'base', 'component', *editable}:
        raise ValueError('The draft must contain only the editable fields for its component')
    instructions = {name: row['instruction'] for name, row in current['components'].items()}
    instructions[component] = draft['instruction']
    threshold = (draft['normal_confidence_threshold'] if component == 'memory'
                 else current['components']['memory']['normal_confidence_threshold'])
    updated = version(instructions, current['identity'], normal_confidence_threshold=threshold,
                      threshold_profiles=current['components']['decision'].get('threshold_profiles'))
    if updated['components'] == current['components']:
        return _report(base_path, current)
    return _report(save_version(args.versions, updated), updated)

def _named_init(args):
    root = Path(args.versions).parent
    return dict(component_versions=initialize_authored_versions(root, args.normal_confidence_threshold))

def _named_draft(args):
    root = Path(args.versions).parent
    overrides = version_overrides(args.component_version)
    name = args.component
    if overrides.keys() - {name}:
        raise ValueError('Specify only the version of the component being edited')
    label, settings = authored_version_settings(root, name, overrides.get(name))
    value = dict(protocol=EXPERIMENT_DRAFT, component=name, base=label, **settings)
    immutable_json(args.output, value)
    return dict(path=str(Path(args.output).resolve()), component=name, version=label)

def _named_publish(args):
    root = Path(args.versions).parent
    value = read_json(args.draft)
    if not isinstance(value, dict) or value.get('protocol') != EXPERIMENT_DRAFT:
        raise ValueError('Use a named component draft created by harnessad policy draft')
    component = value.get('component')
    base = value.get('base')
    if not isinstance(component, str) or component not in COMPONENTS or not isinstance(base, str):
        raise ValueError('Set the component name and base version')
    required = {'protocol', 'component', 'base', 'instruction'}
    if component == 'memory':
        required.add('normal_confidence_threshold')
    optional = {'threshold_profiles'} if component == 'decision' else set()
    if not required <= value.keys() <= required | optional:
        raise ValueError('The draft must contain only the editable fields for its component')
    label, path = publish_authored_version(root, component, base, value)
    return dict(component=component, version=label, path=str(path))

def add_commands(commands, *, named=False):
    policy = commands.add_parser('policy', help='Manage the nine independent JSON component histories')
    actions = policy.add_subparsers(dest='policy_action', required=True)
    init = actions.add_parser('init', help='Initialize the directory with the nine packaged instructions')
    init.add_argument('--normal-confidence-threshold', type=float, required=True)
    init.set_defaults(execute=_named_init if named else _init)
    draft = actions.add_parser('draft', help='Export an editable JSON draft for one component')
    draft.add_argument('--component', choices=COMPONENTS, required=True)
    draft.add_argument('--component-version', action='append', default=[], metavar='NAME=vN')
    draft.add_argument('--output', required=True)
    draft.set_defaults(execute=_named_draft if named else _draft)
    publish = actions.add_parser('publish', help='Seal a new version of the edited component')
    publish.add_argument('--draft', required=True)
    publish.set_defaults(execute=_named_publish if named else _publish)
    for action in (init, draft, publish):
        if named:
            action.set_defaults(versions='versions')
        else:
            action.add_argument('--versions', default='versions', help='Component version directory (default: ./versions)')
