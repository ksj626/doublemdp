"""Build immutable studies from tasks, methods, seeds, and explicit overrides."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import re

from doublemdp.registry import METHODS, ROOT, RQL_METHODS, backend, merge_config
from doublemdp.runtime.environments import interpreter
from .configuration import config_hash, flatten, resolve_config, task_spec
from .overrides import assignment, combinations, put
from .budgets import budget_adaptation
from .files import sha256, slug


def canonical_task(task):
    if ':' in task:
        return task
    return ('toy:' if task in ('complex_maze2d', 'navigation3d', 'bandit3d')
            else 'ogbench:') + task


def dataset_for(task, data_root, explicit):
    if task in explicit:
        return Path(explicit[task]).expanduser().resolve()
    catalog = data_root / 'catalog.json'
    if catalog.is_file():
        record = json.loads(catalog.read_text()).get('datasets', {}).get(task)
        if record and Path(record['path']).is_file():
            return Path(record['path']).resolve()
    name = task.split(':', 1)[1]
    suite = task.split(':', 1)[0]
    if suite == 'toy':
        filenames = [f'{name}.npz', f'{name}_main_seed20261102.npz' if name == 'bandit3d'
                     else f'{name}_stitching_supported_seed20261102.npz']
        roots = [data_root / 'toys', data_root.parent / 'expansion/datasets/toys']
    elif suite == 'ogbench':
        from doublemdp.benchmarks.inventory import resolve
        spec = resolve(task)
        filenames = [spec['dataset'] + ('.shards.json' if spec.get('shards', 1) > 1 else '.npz')]
        roots = [data_root / 'ogbench']
    else:
        raise ValueError(f'Pass --dataset {task}=/absolute/path for {suite} datasets')
    for directory in roots:
        for filename in filenames:
            if (directory / filename).is_file():
                return (directory / filename).resolve()
    raise FileNotFoundError(f'Dataset missing for {task}: {roots[0] / filenames[0]}. '
                            'Use `doublemdp data` or --dataset TASK=PATH.')


def configure_chunk(config, horizon, mode):
    """Apply a deployment horizon while keeping its scientific identity explicit."""
    if horizon is None:
        return
    if type(horizon) is not int or horizon < 1:
        raise ValueError('Action chunk length must be a positive integer')
    agent = config['agent']
    if config['env'] in ('bandit', 'bandit3d'):
        horizon = 1
    if mode == 'native':
        if config['method'] in RQL_METHODS and horizon > 1 and config['protocol'].get('sampling', '').startswith('common_uniform'):
            raise ValueError('Native RQL H>1 requires a native_reproduction source profile; controlled comparisons use --chunk-mode common')
        if 'h' in agent:
            agent['h'] = horizon
        elif 'horizon_length' in agent:
            agent['horizon_length'] = horizon
            agent['action_chunking'] = horizon > 1
        elif horizon != 1:
            raise ValueError(f'{config["method"]} has no native chunk objective; use --chunk-mode common')
    else:
        if config['profile'] != 'controlled_comparison':
            raise ValueError('Common chunks require --profile controlled_comparison')
        if 'h' in agent:
            agent['h'] = 1
        if 'horizon_length' in agent:
            agent['horizon_length'] = 1
        if horizon > 1:
            if config['data'].get('modality') == 'image' or config.get('protocol', {}).get('goal_conditioning'):
                raise ValueError('The common multi-action port is validated for state, reward-single-task data only')
            gamma = float(agent.get('discount', agent.get('gamma', agent.get('critic', {}).get('discount', .99))))
            for key in ('discount', 'gamma'):
                if key in agent:
                    agent[key] = gamma ** horizon
            if 'discount' in agent.get('critic', {}):
                agent['critic']['discount'] = gamma ** horizon
            config['action_chunk_port'] = dict(name='common_flat_smdp_v1', horizon=horizon,
                primitive_discount=gamma, macro_discount=gamma ** horizon)
    config['metadata']['action_chunk_length'] = horizon


def resolved_configuration(method, task, *, seed=0, profile='controlled_comparison',
                           source_profile=None, source_variant=None, base=None, settings=(),
                           allow_new=False, action_chunk_length=None, chunk_mode='common'):
    original = resolve_config(method, task, profile, seed=seed,
                              source_profile=source_profile, source_variant=source_variant)
    config = merge_config(original['config'], base or {})
    agent_settings = []
    for key, value in settings:
        if key == 'action_chunk_length':
            action_chunk_length = value
            continue
        if key.startswith('visualization.pointmaze.') and 'pointmaze' not in config.get('visualization', {}):
            # A single mixed-task sweep may configure the spatial diagnostic.
            # Validate the setting, then omit it from jobs without a spatial probe.
            from doublemdp.visualization.pointmaze import options
            options({'visualization': {'pointmaze': {key.removeprefix('visualization.pointmaze.'): value}}})
            continue
        put(config, key, value, allow_new=allow_new)
        if key.startswith('agent.'):
            agent_settings.append((key, value))
        mirrors = {'protocol.training_steps': 'steps', 'protocol.batch_size': 'batch_size',
                   'protocol.eval_episodes': 'eval_episodes', 'protocol.eval_interval': 'eval_interval',
                   'protocol.evaluation_seed': 'evaluation_seed'}
        if key in mirrors:
            config[mirrors[key]] = value
    if config['profile'] == 'controlled_comparison':
        config['agent'] = merge_config(config['agent'], budget_adaptation(method, config['agent'], config['steps']))
        config['agent'] = merge_config(config['agent'], (base or {}).get('agent', {}))
        for key, value in agent_settings:
            put(config, key, value, allow_new=allow_new)
    if config['method'] != method or config['seed'] != seed or config['env'] != original['config']['env']:
        raise ValueError('Use --agents, --seeds, and --tasks to change experiment identity')
    if config['profile'] != original['config']['profile']:
        raise ValueError('Use --profile to select the scientific protocol')
    configure_chunk(config, action_chunk_length, chunk_mode)
    if task.startswith('toy:'):
        config['data'].update(id='', canonical_task_id=task)
    # Synchronize protocol mirrors. Resolve again to preserve native-override audit.
    for top, nested in (('steps', 'training_steps'), ('batch_size', 'batch_size'),
                        ('eval_episodes', 'eval_episodes'), ('eval_interval', 'eval_interval'),
                        ('evaluation_seed', 'evaluation_seed')):
        config['protocol'][nested] = config[top]
    if 'batch_size' in config['agent']:
        config['agent']['batch_size'] = config['batch_size']
    if 'action_chunk_port' not in config:
        config['metadata']['action_chunk_length'] = config['agent'].get('h',
            config['agent'].get('horizon_length', 1) if config['agent'].get('action_chunking') else 1)
    # Pass only changed fields: feeding an entire resolved native config back into
    # the resolver would include operational provenance in its scientific hash.
    overrides = {key: value for key, value in config.items() if original['config'].get(key) != value}
    resolved = resolve_config(method, task, profile, overrides=overrides, seed=seed,
                              source_profile=source_profile, source_variant=source_variant)
    from doublemdp.training.validation import validate_config
    validate_config(resolved['config'])
    return resolved


def build_study(*, study_root, tasks, methods, seeds, runtimes, data_root, datasets=(),
                base=None, settings=(), method_settings=(), axes=(), profile='controlled_comparison',
                source_profile=None, source_variant=None, action_chunk_length=None,
                chunk_mode='common', allow_new=False, render='osmesa', device='cuda:0'):
    root = Path(study_root).expanduser().resolve()
    tasks = [canonical_task(task) for task in tasks]
    if not tasks or len(set(tasks)) != len(tasks):
        raise ValueError('Choose distinct tasks')
    if not methods or len(set(methods)) != len(methods) or set(methods) - set(METHODS):
        raise ValueError('Choose distinct registered agents')
    if not seeds or len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds):
        raise ValueError('Choose distinct nonnegative seeds')
    explicit = {}
    for item in datasets:
        task, sep, path = item.partition('=')
        if not sep:
            if len(tasks) != 1:
                raise ValueError('With multiple tasks, use --dataset TASK=PATH')
            task, path = tasks[0], item
        task = canonical_task(task)
        if task not in tasks or task in explicit:
            raise ValueError(f'Duplicate or unselected dataset task: {task}')
        explicit[task] = path
    per_method = {method: [] for method in methods}
    for item in method_settings:
        method, sep, text = item.partition(':')
        if not sep or method not in per_method:
            raise ValueError('--agent-set requires selected_agent:dotted.key=VALUE')
        per_method[method].append(assignment(text))
    common = [assignment(item) for item in settings]
    variants = {method: combinations(axes, method=method) for method in methods}
    task_rows, jobs, artifacts = [], [], {}
    seen_configurations = set()
    for task in tasks:
        spec = task_spec(task)  # Validate before hashing files or creating jobs.
        path = dataset_for(task, Path(data_root).expanduser().resolve(), explicit)
        fingerprint = sha256(path)
        suite = task.split(':', 1)[0]
        task_rows.append(dict(id=task, suite=suite, dataset=str(path), dataset_sha256=fingerprint,
                              dataset_bytes=path.stat().st_size))
        for method in methods:
            python = interpreter(backend(method), runtimes)
            for variant in variants[method]:
                for seed in seeds:
                    user_base = deepcopy(base or {})
                    if backend(method) == 'torch':
                        user_base.setdefault('agent', {})['device'] = device
                    user_base.update(dataset=str(path), interpreter=python,
                        execution=dict(runtimes=runtimes, render=render, device=device),
                        protocol=merge_config(user_base.get('protocol', {}),
                                              dict(seeds=list(seeds), seed_count=len(seeds))))
                    resolved = resolved_configuration(method, task, seed=seed, profile=profile,
                        source_profile=source_profile, source_variant=source_variant, base=user_base,
                        settings=common + per_method[method] + list(variant.items()), allow_new=allow_new,
                        action_chunk_length=action_chunk_length, chunk_mode=chunk_mode)
                    config = resolved['config']
                    if config['dataset'] != str(path) or config['interpreter'] != python:
                        raise ValueError('Use --dataset and runtime options to change inputs/interpreters')
                    # Bandits collapse H sweeps to H=1. Do not run/count the same
                    # effective configuration and training seed twice.
                    signature = config_hash(config)
                    if signature in seen_configurations:
                        continue
                    seen_configurations.add(signature)
                    effective_variant = {key: deepcopy(value) for key, value in variant.items()
                                         if not key.startswith('visualization.pointmaze.')
                                         or 'pointmaze' in config.get('visualization', {})}
                    if 'action_chunk_length' in effective_variant:
                        effective_variant['action_chunk_length'] = config['metadata']['action_chunk_length']
                    variant_id = config_hash(effective_variant)[:10]
                    identifier = f'{slug(task)}__{method}__{variant_id}__seed{seed}'
                    output = root / 'runs' / slug(task) / method / variant_id / f'seed_{seed}'
                    config['output'] = str(output)
                    config_path = root / 'configs' / f'{identifier}.json'
                    provenance_path = root / 'configs' / f'{identifier}.provenance.json'
                    # Output is operational. Refresh its provenance and full config identity.
                    resolved['config_hash'] = config_hash(config)
                    for entry in resolved['provenance']:
                        if entry['parameter'] == 'output':
                            entry['value'] = str(output)
                    if not any(entry['parameter'] == 'output' for entry in resolved['provenance']):
                        resolved['provenance'].append(dict(parameter='output', value=str(output),
                            source='study plan', source_commit=None, source_key='study_root/task/method/grid/seed',
                            priority=1000, reason='Unique operational output path'))
                    artifacts[config_path] = config
                    artifacts[provenance_path] = resolved
                    jobs.append(dict(id=identifier, suite=suite, task=task, method=method, seed=seed,
                        config_path=str(config_path), provenance_path=str(provenance_path), output=str(output),
                        interpreter=python, dataset=str(path), dataset_sha256=fingerprint,
                        config_hash=resolved['config_hash'], condition_hash=resolved['condition_hash'],
                        steps=config['steps'], action_chunk_length=config['metadata']['action_chunk_length'],
                        grid=effective_variant, status='pending'))
    settings_record = dict(tasks=tasks, methods=list(methods), seeds=list(seeds), profile=profile,
        source_profile=source_profile, source_variant=source_variant, base=base, settings=list(settings),
        method_settings=list(method_settings), axes=list(axes), runtimes=runtimes, render=render, device=device,
        action_chunk_length=action_chunk_length, chunk_mode=chunk_mode, allow_new=allow_new)
    plan = dict(schema_version=1, name='configured_study_v1', study_root=str(root), source_root=str(ROOT),
        created_at_utc=datetime.now(timezone.utc).isoformat(), settings=settings_record,
        settings_hash=config_hash(settings_record), methods=list(methods), seeds=list(seeds),
        tasks=task_rows, jobs=jobs, job_count=len(jobs), status='prepared_not_started',
        scientific_status='explicit_resolved_configuration',
        protocol=dict(name='configured_study_v1', profile=profile, grid=list(axes),
                      interpretation=['Final requested-budget results; scientific overrides and ports are explicit.']))
    return plan, artifacts
