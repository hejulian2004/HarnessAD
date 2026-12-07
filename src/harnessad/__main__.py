import argparse
import json
import sys

from harnessad.learning import policy_authoring
from harnessad.workflows import experiments, paper

def legacy_main(argv=None, *, client_factory=None):
    parser = argparse.ArgumentParser(description='HarnessAD industrial anomaly detection and evolution')
    commands = parser.add_subparsers(dest='stage', required=True)
    for name, description in (
        ('detect', 'Run Detection with frozen component instructions'),
        ('evolve', 'Audit discovery trajectories and maintain the nine components'),
        ('evaluate', 'Evaluate a frozen harness with fresh visual memory'),
    ):
        entry = commands.add_parser(name, help=description)
        entry.add_argument('--config', required=True, help='Explicit experiment JSON')
        entry.add_argument('--manifest', required=True, help='Sealed version-1 image inventory')
        entry.add_argument('--output', required=True)
        if name == 'evaluate':
            entry.add_argument('--policy', required=True, help='final_policy.json exported by a completed Evolution run')
        else:
            entry.add_argument('--versions', help='Component version directory (default: ./versions)')
            selection = entry.add_mutually_exclusive_group()
            selection.add_argument('--policy', help='Pin a sealed selection of all nine component versions')
            selection.add_argument('--component-version', action='append', default=[], metavar='NAME=vN',
                                   help='Pin one component version, with latest versions for the other components')
        entry.add_argument('--backbone', choices=paper.BACKBONES, default='deepseek')
        entry.add_argument('--prepare-only', action='store_true')
        entry.add_argument('--resume', action='store_true')
        entry.set_defaults(dataset=None)
        if name == 'evaluate':
            entry.add_argument('--dataset', choices=paper.DATASETS, required=True)
    pause = commands.add_parser('pause', help='Pause at the next task admission boundary')
    pause.add_argument('--output', required=True)
    policy_authoring.add_commands(commands)
    commands.add_parser('vfm-adapt', help='Export a training-authorized memory snapshot or run offline adaptation',
                        add_help=False)
    actual = list(sys.argv[1:] if argv is None else argv)
    if actual[:1] == ['vfm-adapt']:
        from harnessad.models.vfm_adapt import main as adapt
        return adapt(actual[1:])
    args = parser.parse_args(actual)
    if args.stage == 'pause':
        return paper.pause(args.output)
    if args.stage == 'policy':
        return args.execute(args)
    return paper.run(args, client_factory=client_factory)

def main(argv=None, *, client_factory=None):
    parser = argparse.ArgumentParser(description='HarnessAD industrial anomaly detection and evolution')
    parser.add_argument('--root', help='HarnessAD project directory')
    commands = parser.add_subparsers(dest='stage', required=True)
    experiment = commands.add_parser('experiment', help='Register and control named experiments')
    actions = experiment.add_subparsers(dest='action', required=True)
    actions.add_parser('register').add_argument('--spec', required=True, help='Experiment parameters JSON')
    for action in ('run', 'status', 'pause', 'resume'):
        command = actions.add_parser(action)
        command.add_argument('name')
        if action == 'resume':
            command.add_argument('--first-byte-timeout', type=int, metavar='SECONDS')
            command.add_argument('--stream-idle-timeout', type=int, metavar='SECONDS')
            command.add_argument('--timeout-retries', type=int, choices=range(4))
            command.add_argument('--unlimited-detection', action='store_true',
                                 help='Remove the model-turn and tool-call budgets for Detection tasks')
            command.add_argument('--cache-profile', metavar='PATH',
                                 help='Enable a GPU and host reference cache for this experiment')
    for workflow in ('detect', 'evolve', 'evaluate'):
        commands.add_parser(workflow).add_argument('--experiment', required=True)
    commands.add_parser('pause').add_argument('--experiment', required=True)
    adapt = commands.add_parser('vfm-adapt', help='Export or train in a named experiment')
    adapt_actions = adapt.add_subparsers(dest='adapt_action', required=True)
    for action in ('export', 'train'):
        adapt_actions.add_parser(action).add_argument('--experiment', required=True)
    policy_authoring.add_commands(commands, named=True)
    args = parser.parse_args(argv)
    root = experiments.project_root(args.root)
    if args.stage == 'policy':
        if args.versions == 'versions':
            args.versions = str(root / 'versions')
        return args.execute(args)
    if args.stage == 'experiment':
        if args.action == 'register':
            return experiments.register(root, args.spec)
        if args.action in {'pause', 'status'}:
            return experiments.status(root, args.name, pause=args.action == 'pause')
        if args.action == 'resume':
            transport = dict(stream_first_byte_timeout_seconds=args.first_byte_timeout,
                             stream_idle_timeout_seconds=args.stream_idle_timeout,
                             timeout_retries=args.timeout_retries)
            return experiments.run(root, args.name, client_factory=client_factory,
                                   transport={key: value for key, value in transport.items() if value is not None},
                                   unlimited_detection=args.unlimited_detection,
                                   cache_profile=args.cache_profile)
        return experiments.run(root, args.name, client_factory=client_factory)
    if args.stage == 'pause':
        return experiments.status(root, args.experiment, pause=True)
    workflow = 'vfm-' + args.adapt_action if args.stage == 'vfm-adapt' else args.stage
    return experiments.run(root, args.experiment, workflow=workflow, client_factory=client_factory)

def cli():
    try:
        result = main()
    except (OSError, ValueError, RuntimeError) as exc:
        print(f'{type(exc).__name__}: {exc}', file=sys.stderr)
        return 1
    if result is not None:
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    return 0

if __name__ == '__main__':
    sys.exit(cli())
