"""One command for setup, configuration, data, sweeps, evaluation, and reports."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from doublemdp.registry import METHODS, PROTOCOLS, ROOT, backend, method_spec


def runtime_options(parser):
    parser.add_argument('--conda-root', type=Path, help='Conda installation root; otherwise use saved setup/discovery')


def configuration_options(parser):
    parser.add_argument('--profile', choices=PROTOCOLS, default='controlled_comparison')
    parser.add_argument('--source-profile', help='Native source budget/profile, e.g. official_code or paper_budget')
    parser.add_argument('--source-variant', help='Registered agent variant, e.g. advanced')
    parser.add_argument('--config', type=Path, help='JSON overrides; command-line settings take precedence')
    parser.add_argument('--set', dest='settings', action='append', default=[], metavar='KEY=VALUE',
                        help='Repeatable dotted override; values are JSON or unquoted strings')
    parser.add_argument('--allow-new-keys', action='store_true', help='Allow intentional extensions absent from defaults')
    parser.add_argument('--action-chunk-length', '--chunk-size', type=int,
                        help='Joint action horizon H; one-step bandits always use H=1')
    parser.add_argument('--chunk-mode', choices=['common', 'native'], default='common',
                        help='common: shared SMDP port; native: algorithm-specific chunk objective')
    for name in ('steps', 'batch-size', 'eval-episodes', 'eval-interval', 'save-interval',
                 'log-interval', 'evaluation-seed'):
        parser.add_argument('--' + name, type=int)
    parser.add_argument('--record-video', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--dataset-size', type=float, metavar='PERCENT',
                        help='Single dataset percentage; equivalent to --set dataset_subset.percent=PERCENT. Sweep with --grid')
    parser.add_argument('--dataset-sampling', choices=['reward_softmax', 'uniform'],
                        help='Trajectory selection: paper-style softmax(mean reward), or uniform')
    parser.add_argument('--dataset-seed', type=int,
                        help='Subset seed; default follows each training seed, shared across agents')


def resolved_options(args):
    base = json.loads(args.config.read_text()) if args.config else {}
    if not isinstance(base, dict):
        raise ValueError('--config must contain a JSON object')
    for name in ('steps', 'batch_size', 'eval_episodes', 'eval_interval', 'save_interval',
                 'log_interval', 'evaluation_seed', 'record_video'):
        if getattr(args, name) is not None:
            base[name] = getattr(args, name)
    for field, value in (('strategy', args.dataset_sampling), ('seed', args.dataset_seed)):
        if value is not None:
            base.setdefault('dataset_subset', {})[field] = value
    if args.dataset_size is not None:
        base.setdefault('dataset_subset', {})['percent'] = args.dataset_size
    return dict(base=base, settings=args.settings, profile=args.profile,
        source_profile=args.source_profile, source_variant=args.source_variant,
        action_chunk_length=args.action_chunk_length, chunk_mode=args.chunk_mode,
        allow_new=args.allow_new_keys)


def launch_options(parser):
    parser.add_argument('--gpus', default='auto', help='auto, cpu, or comma-separated allocated indices')
    parser.add_argument('--grace-seconds', type=float, default=120,
                        help='Checkpoint grace after an explicit stop or interrupt')
    parser.add_argument('--retry-failed', action='store_true')


def launch(args, plan):
    from doublemdp.experiments.launcher import main as launch_main
    if not Path(plan).is_file():
        raise FileNotFoundError(f'Study plan not found: {plan}')
    gpus = args.gpus
    if gpus == 'auto':
        try:
            indices = subprocess.check_output(['nvidia-smi', '--query-gpu=index',
                '--format=csv,noheader'], text=True, stderr=subprocess.DEVNULL, timeout=15).split()
        except (OSError, subprocess.SubprocessError):
            indices = []
        visible = os.environ.get('CUDA_VISIBLE_DEVICES')
        if visible is not None:
            allocation = [item.strip() for item in visible.split(',') if item.strip()]
            if any(not item.isdigit() for item in allocation):
                raise ValueError('Auto GPU discovery needs numeric CUDA_VISIBLE_DEVICES indices; '
                                 'select an explicit allocated --gpus list, or --gpus cpu.')
            indices = [index for index in indices if index in allocation]
        if not indices:
            raise ValueError('No GPUs detected. Choose --gpus cpu explicitly for a CPU run.')
        gpus = ','.join(indices)
    command = ['--plan', str(plan), '--gpus', gpus,
               '--grace-seconds', str(args.grace_seconds)]
    if args.retry_failed:
        command.append('--retry-failed')
    return launch_main(command)


def plan_path(path):
    path = Path(path).expanduser().resolve()
    return path if path.suffix == '.json' else path / 'plan.json'


def evaluate(args):
    from doublemdp.runtime.environments import load_runtimes, interpreter, worker_environment
    target = Path(args.target).expanduser().resolve()
    study_plan = target / 'plan.json' if target.is_dir() else target
    plan = json.loads(study_plan.read_text()) if study_plan.name == 'plan.json' else None
    if plan:
        jobs = plan['jobs']
        source = study_plan.parent / 'source'
        if not source.is_dir():
            source = ROOT
    else:
        directory = target.parent if target.suffix == '.pkl' else target
        config = json.loads((directory / 'config.json').read_text())
        jobs = [dict(output=str(directory), method=config['method'], config_path=str(directory / 'config.json'))]
        source = ROOT
        for ancestor in directory.parents:
            if (ancestor / 'plan.json').exists() and (ancestor / 'source').is_dir():
                source = ancestor / 'source'
                break
    ran = 0
    for job in jobs:
        output = Path(job['output'])
        checkpoint = target if target.suffix == '.pkl' else output / 'checkpoint.pkl'
        if not checkpoint.exists():
            if not plan:
                raise FileNotFoundError(checkpoint)
            continue
        config_path = output / 'config.json'
        config = json.loads(config_path.read_text())
        runtimes = load_runtimes(conda_root=args.conda_root) if args.conda_root else config.get('execution', {}).get('runtimes') or load_runtimes()
        python = interpreter(backend(job['method']), runtimes) if args.conda_root or not job.get('interpreter') else job['interpreter']
        env = worker_environment(python, args.gpu, source, render=args.render, runtimes=runtimes)
        destination = output / 'reevaluations' / str(time.time_ns())
        command = [python, str(ROOT / 'doublemdp/evaluation/checkpoints.py'),
                   '--checkpoint', str(checkpoint), '--destination', str(destination)]
        if args.episodes is not None:
            command += ['--episodes', str(args.episodes)]
        if args.evaluation_seed is not None:
            command += ['--evaluation-seed', str(args.evaluation_seed)]
        if args.record_video:
            command += ['--record-video']
        subprocess.run(command, env=env, cwd=source, check=True)
        ran += 1
    if not ran:
        raise ValueError('No checkpoints available for evaluation')
    if plan:
        from doublemdp.reporting.study import summarize
        summarize(study_plan)
        print(study_plan.parent / 'exports/index.html')
    else:
        from doublemdp.reporting.run import report_run
        print(report_run(directory))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog='doublemdp', description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('setup', help='Create/install conda environments; use setup --help', add_help=False)
    listing = sub.add_parser('list', help='List agents or registered tasks')
    listing.add_argument('kind', choices=['agents', 'tasks'], default='agents', nargs='?')
    listing.add_argument('--suite', help='toy, ogbench, d4rl, robomimic')
    config = sub.add_parser('config', help='Print resolved configuration without running or loading data')
    config.add_argument('--agent', choices=METHODS, required=True)
    config.add_argument('--task', required=True)
    config.add_argument('--seed', type=int, default=0)
    config.add_argument('--flat', action='store_true', help='Show dotted keys for --set')
    configuration_options(config)
    sweep = sub.add_parser('sweep', help='Prepare or execute a task × agent × seed × parameter grid')
    sweep.add_argument('--study', type=Path, required=True)
    sweep.add_argument('--tasks', '--envs', '--env', nargs='+', required=True)
    sweep.add_argument('--agents', '--agent', nargs='+', default=list(METHODS))
    sweep.add_argument('--seeds', type=int, nargs='+', default=[0, 1])
    sweep.add_argument('--dataset', dest='datasets', action='append', default=[], metavar='[TASK=]PATH')
    sweep.add_argument('--data-root', type=Path, default=Path.home() / 'doublemdp_outputs/datasets')
    sweep.add_argument('--agent-set', action='append', default=[], metavar='AGENT:KEY=VALUE')
    sweep.add_argument('--grid', action='append', default=[], metavar='KEY=[VALUES]', help='Cartesian JSON axes; repeat for multiple parameters. agent.bootstrap_chain applies only to FIN')
    sweep.add_argument('--prepare-only', '--dry-run', action='store_true', help='Save reviewable configs, plan, and empty report; do not train')
    sweep.add_argument('--render', choices=['osmesa', 'egl'], default='osmesa')
    configuration_options(sweep)
    runtime_options(sweep)
    launch_options(sweep)
    resume = sub.add_parser('resume', help='Resume an immutable study using its frozen source and runtime')
    resume.add_argument('study', type=Path)
    launch_options(resume)
    stop = sub.add_parser('stop', help='Request checkpoint stop of one study')
    stop.add_argument('study', type=Path)
    report = sub.add_parser('report', help='Refresh CSVs, plots, and HTML gallery together')
    report.add_argument('target', type=Path, help='Study directory/plan or a single run directory')
    evaluation = sub.add_parser('evaluate', help='Evaluate saved checkpoints, then refresh reports')
    evaluation.add_argument('target', help='Study directory/plan or single run/checkpoint')
    evaluation.add_argument('--episodes', type=int)
    evaluation.add_argument('--evaluation-seed', type=int)
    evaluation.add_argument('--record-video', action='store_true')
    evaluation.add_argument('--gpu', default='0', help='One GPU index, or cpu')
    evaluation.add_argument('--render', choices=['osmesa', 'egl'], default='osmesa')
    runtime_options(evaluation)
    sub.add_parser('data', help='Download OGBench data or generate toys; use data --help', add_help=False)
    sub.add_parser('test', help='Run core, agent, or historical tests in their conda runtimes', add_help=False)
    argv = list(sys.argv[1:] if argv is None else argv)
    # These modules have their own focused parsers and stay backend-lazy.
    if argv and argv[0] in ('setup', 'data', 'test'):
        if argv[0] == 'setup':
            from doublemdp.runtime.setup import main as command_main
        elif argv[0] == 'data':
            from doublemdp.experiments.datasets import main as command_main
        else:
            from doublemdp.runtime.testing import main as command_main
        return command_main(argv[1:])
    args = parser.parse_args(argv)
    try:
        if args.command == 'list':
            if args.kind == 'agents':
                for name in METHODS:
                    spec = method_spec(name)
                    print(f'{name:18} {spec["backend"]:6} {spec["entry_point"]}')
            else:
                from doublemdp.benchmarks.inventory import inventory
                if args.suite in (None, 'toy'):
                    print('\n'.join('toy:' + name for name in ('complex_maze2d', 'navigation3d', 'bandit3d')))
                if args.suite != 'toy':
                    print('\n'.join(row['id'] for row in inventory(args.suite)))
        elif args.command == 'config':
            from doublemdp.experiments.planning import canonical_task, resolved_configuration
            from doublemdp.experiments.overrides import assignment
            from doublemdp.experiments.configuration import flatten
            options = resolved_options(args)
            options['settings'] = [assignment(value) for value in options['settings']]
            result = resolved_configuration(args.agent, canonical_task(args.task), seed=args.seed, **options)['config']
            print(json.dumps(flatten(result) if args.flat else result, indent=2))
        elif args.command == 'sweep':
            from doublemdp.experiments.planning import build_study
            from doublemdp.experiments.storage import write_plan
            from doublemdp.reporting.study import summarize
            from doublemdp.runtime.environments import load_runtimes
            methods = list(METHODS) if args.agents == ['all'] else args.agents
            options = resolved_options(args)
            # Short controlled defaults belong to the CLI, never native reproduction.
            if args.profile == 'controlled_comparison':
                defaults = dict(steps=100000, eval_episodes=30, eval_interval=100000,
                                save_interval=10000, log_interval=1000, record_video=True,
                                keep_checkpoints=False, development=None)
                options['base'] = {**defaults, **options['base']}
                if args.eval_interval is None and 'eval_interval' not in (json.loads(args.config.read_text()) if args.config else {}):
                    options['base']['eval_interval'] = options['base']['steps']
            plan = write_plan(*build_study(study_root=args.study, tasks=args.tasks, methods=methods,
                seeds=args.seeds, runtimes=load_runtimes(conda_root=args.conda_root), data_root=args.data_root,
                datasets=args.datasets, method_settings=args.agent_set, axes=args.grid,
                render=args.render, device='cpu' if args.gpus == 'cpu' else 'cuda:0', **options))
            path = Path(plan['study_root']) / 'plan.json'
            summarize(path)
            print(f'{plan["job_count"]} jobs prepared: {path}', flush=True)
            return 0 if args.prepare_only else launch(args, path)
        elif args.command == 'resume':
            return launch(args, plan_path(args.study))
        elif args.command == 'stop':
            from doublemdp.experiments.launcher import main as launcher
            path = plan_path(args.study)
            if not path.is_file():
                raise FileNotFoundError(f'Study plan not found: {path}')
            return launcher(['--plan', str(path), '--stop'])
        elif args.command == 'report':
            path = plan_path(args.target)
            if path.name == 'plan.json' and path.exists():
                from doublemdp.reporting.study import summarize
                result = summarize(path)
                print(json.dumps(result['status_counts'], indent=2))
                print(path.parent / 'exports/index.html')
            else:
                from doublemdp.reporting.run import report_run
                print(report_run(args.target))
        elif args.command == 'evaluate':
            return evaluate(args)
    except (ValueError, KeyError, FileNotFoundError) as error:
        parser.error(str(error))
    return 0
