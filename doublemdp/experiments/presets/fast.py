#!/usr/bin/env python3
"""Prepare an immutable, source-documented fast comparison; never start training."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import re
import subprocess
import sys

from doublemdp.registry import ROOT
from doublemdp.experiments.configuration import config_hash, flatten, resolve_config
from doublemdp.registry import METHODS

PROTOCOL_PATH = ROOT / 'configs/fast_comparison_protocol.json'
DEFAULT_DATA = Path.home() / 'doublemdp_outputs/datasets/ogbench'
DEFAULT_TOYS = Path.home() / 'doublemdp_outputs/expansion/datasets/toys'
JAX = str(Path.home() / 'miniforge3/envs/doublemdp-jax/bin/python')
TORCH = str(Path.home() / 'miniforge3/envs/doublemdp-torch/bin/python')
FQL_TABLE = 'https://arxiv.org/html/2502.02538v2#A5.T6'


from doublemdp.experiments.files import sha256, slug


def selected_tasks(protocol, selection_seed, dataset_dir, toy_dir):
    rng = random.Random(selection_seed)
    tasks = []
    for stratum in protocol['ogbench_strata']:
        task_number = rng.choice([1, 2, 3, 4, 5])
        dataset = stratum['dataset']
        task = 'ogbench:' + dataset.replace('-v0', f'-singletask-task{task_number}-v0')
        tasks.append(dict(id=task, suite='ogbench', task_number=task_number,
                          dataset=str((dataset_dir / (dataset + '.npz')).resolve()),
                          property=stratum['property'], candidate_task_ids=[1, 2, 3, 4, 5]))
    for task, filename in protocol['toy_datasets'].items():
        tasks.append(dict(id='toy:' + task, suite='toy', dataset=str((toy_dir / filename).resolve()),
                          property='secondary contextual multimodal bandit' if task == 'bandit3d'
                          else 'fixed sparse-reward supported-stitching navigation'))
    return tasks


def family_tuning(method, task):
    """Published OGBench settings without modifying any algorithm implementation."""
    if not task.startswith('ogbench:'):
        return {}
    locomotion = 'maze-' in task
    cube = 'cube-double-' in task
    if method == 'iql':
        return dict(expectile=.9, temperature=.3 if cube else 10.)
    if method == 'rebrac':
        return dict(actor_bc_coef=.003 if locomotion else .1,
                    critic_bc_coef=0. if cube else .01)
    if method == 'idql':
        return dict(N=32, critic_hyperparam=.7 if locomotion else .9,
                    critic_hidden_dims=[512, 512] if locomotion else [256, 256])
    return {}


from doublemdp.experiments.budgets import budget_adaptation


def build_plan(*, study_root, source_root=ROOT, seeds=(0,), ogbench_steps=100000,
               toy_steps=100000, task_selection_seed=20261103, eval_episodes=30,
               dataset_dir=DEFAULT_DATA, toy_dir=DEFAULT_TOYS, record_video=False,
               jax_python=JAX, torch_python=TORCH, methods=METHODS, action_chunk_length=1):
    """Resolve all configs before writing any run artifacts or starting work."""
    study_root = Path(study_root).resolve()
    source_root = Path(source_root).resolve()
    seeds = list(seeds)
    methods = list(methods)
    if not 1 <= len(seeds) <= 2 or len(set(seeds)) != len(seeds) or any(s < 0 for s in seeds):
        raise ValueError('Choose one or two distinct nonnegative training seeds')
    if min(ogbench_steps, toy_steps) < 2 or eval_episodes < 1:
        raise ValueError('At least two updates and one evaluation episode are required')
    if action_chunk_length not in (1, 5):
        raise ValueError('Audited fast comparison chunk lengths are 1 and 5')
    if not methods or len(set(methods)) != len(methods) or set(methods) - set(METHODS):
        raise ValueError('Methods must be distinct registered baselines')
    protocol = json.loads(PROTOCOL_PATH.read_text())
    protocol.update(default_training_seeds=seeds, ogbench_steps=ogbench_steps,
                    toy_steps=toy_steps, eval_episodes=eval_episodes,
                    task_selection_seed=task_selection_seed)
    if action_chunk_length > 1:
        protocol.update(name='fast_controlled_chunk_comparison_v2', action_chunk_length=action_chunk_length,
                        chunk_variant='common_flat_smdp_v1', bandit_action_chunk_length=1)
        protocol['interpretation'] = [line for line in protocol['interpretation']
                                     if 'action chunk length 1' not in line]
        protocol['interpretation'] += [
            'Every sequential-task baseline jointly predicts five actions using a common flattened SMDP port; this is not an unchanged native algorithm configuration.',
            'Targets sum discounted primitive rewards and bootstrap with gamma^5. True-terminal suffixes are zero-padded; chunks never cross episodes. All methods share recorded-successor-chunk eligibility.',
            'Base H1 kernels operate on a 5*A dimensional macro action. Native RQL/QAM chunk-specific objectives are not claimed. The one-step bandit stays H1.']
    settings = dict(seeds=seeds, methods=methods, ogbench_steps=ogbench_steps,
                    toy_steps=toy_steps, task_selection_seed=task_selection_seed,
                    eval_episodes=eval_episodes, dataset_dir=str(Path(dataset_dir).resolve()),
                    toy_dir=str(Path(toy_dir).resolve()), record_video=record_video,
                    jax_python=str(jax_python), torch_python=str(torch_python),
                    source_root=str(source_root), protocol_sha256=sha256(PROTOCOL_PATH))
    if action_chunk_length > 1:
        settings['action_chunk_length'] = action_chunk_length
    tasks = selected_tasks(protocol, task_selection_seed, Path(dataset_dir), Path(toy_dir))
    for task in tasks:
        path = Path(task['dataset'])
        if not path.is_file():
            raise FileNotFoundError(f'Fixed dataset missing; no implicit download: {path}')
        task['dataset_sha256'] = sha256(path)
        task['dataset_bytes'] = path.stat().st_size
        sidecar = path.with_suffix('.json')
        if sidecar.is_file():
            task['dataset_metadata'] = json.loads(sidecar.read_text())
    jobs = []
    artifacts = {}
    for task_index, task in enumerate(tasks):
        steps = ogbench_steps if task['suite'] == 'ogbench' else toy_steps
        for method in methods:
            for seed in seeds:
                identifier = f"{task['suite']}__{slug(task['id'])}__{method}__seed{seed}"
                output = study_root / 'runs' / task['suite'] / slug(task['id']) / method / f'seed_{seed}'
                config_path = study_root / 'configs' / (identifier + '.json')
                provenance_path = study_root / 'configs' / (identifier + '.provenance.json')
                base = resolve_config(method, task['id'], profile='controlled_comparison', seed=seed)
                transferred = None
                if task['id'].startswith('ogbench:pointmaze-'):
                    anchor = 'ogbench:antmaze-large-navigate-singletask-task1-v0'
                    transferred = resolve_config(method, anchor, profile='controlled_comparison', seed=seed)
                    base['config']['agent'] = deepcopy(transferred['config']['agent'])
                initial_agent = deepcopy(base['config']['agent'])
                from doublemdp.registry import merge_config
                agent = merge_config(initial_agent, family_tuning(method, task['id']))
                agent = merge_config(agent, budget_adaptation(method, agent, steps))
                h = 1 if task['id'] == 'toy:bandit3d' else action_chunk_length
                primitive_discount = float(agent.get('discount', agent.get('gamma', agent.get('critic', {}).get('discount', .99))))
                if h > 1:
                    for field in ('discount', 'gamma'):
                        if field in agent: agent[field] = primitive_discount ** h
                    if 'discount' in agent.get('critic', {}):
                        agent['critic']['discount'] = primitive_discount ** h
                interpreter = str(torch_python if method == 'diffusion_ql' else jax_python)
                overrides = dict(
                    output=str(output), dataset=task['dataset'], interpreter=interpreter,
                    steps=steps, batch_size=256, eval_episodes=eval_episodes,
                    eval_interval=steps, save_interval=min(10000, steps),
                    log_interval=min(1000, steps), keep_checkpoints=False,
                    record_video=record_video, reward='sparse',
                    evaluation_seed=protocol['evaluation_seed'] + task_index * 1000,
                    scientific_status='fast_controlled_comparison_not_paper_reproduction',
                    development=None, agent=agent,
                    protocol=dict(seeds=seeds, seed_count=len(seeds),
                                  evaluation_at_first_update=False,
                                  checkpoint_rule='final_requested_budget',
                                  sampling='common_uniform_eligible_transition_or_sequence_start',
                                  training_fraction=1., validation_fraction=0.,
                                  reward_preprocessing='saved_benchmark_rewards_no_transform',
                                  observation_normalization=False),
                    metadata=dict(action_chunk_length=h,
                                  candidate_count=agent.get('eval_num_samples', agent.get('candidate_count',
                                      agent.get('N', agent.get('num_action_samples',
                                      agent.get('num_samples', agent.get('best_of_n', 1))))))),
                    fast_comparison=dict(protocol=protocol['name'], total_outer_updates=steps,
                        behavior_pretraining_updates=agent.get('pretrain_steps', 0) if method == 'bdpo' else 0,
                        rl_outer_updates=agent.get('train_steps', steps) if method == 'bdpo' else steps,
                        equal_outer_updates_not_equal_flops=True,
                        data_file_sha256=task['dataset_sha256'], sources=protocol['sources'],
                        pointmaze_parameter_transfer='antmaze-large' if transferred else None,
                        held_out_evaluation='same fixed episodes across all methods and training seeds',
                        architecture_policy='existing pinned method-native architecture; IQL/ReBRAC scalar OGBench tuning is transferred from the FQL baseline study'))
                if h > 1:
                    overrides['action_chunk_port'] = dict(name='common_flat_smdp_v1', horizon=h,
                        primitive_discount=primitive_discount, macro_discount=primitive_discount ** h,
                        parameterization='joint flattened H*A output from base H1 kernel',
                        eligibility='uniform starts with terminal chunk or recorded successor chunk',
                        terminal_suffix='zero actions; zero additional rewards; no bootstrap',
                        deployment='execute predicted actions in order, replan after H steps or environment reset')
                    overrides['fast_comparison']['architecture_policy'] += '; output action dimension expanded H-fold for common SMDP chunk port'
                if record_video:
                    overrides.update(video_selection='first_episode', video_size=384,
                                     video_width=384, video_height=384, video_stride=4)
                if task['suite'] == 'ogbench':
                    overrides['data_options'] = dict(protocol_version='1.2.0')
                    overrides['protocol']['benchmark_version'] = '1.2.0'
                else:
                    # The shared evaluator reserves data.id for the external
                    # benchmark registry. Toys are dispatched through env and
                    # the immutable dataset's kind, as in the working pilots.
                    # Keep their canonical study identity in a separate field.
                    overrides['data'] = dict(id='', canonical_task_id=task['id'])
                resolved = resolve_config(method, task['id'], 'controlled_comparison',
                                          overrides=overrides, seed=seed)
                changed = {k: v for k, v in flatten(agent).items()
                           if flatten(initial_agent).get(k) != v}
                provenance = dict(resolved=resolved, preparation=dict(
                    protocol_file='configs/fast_comparison_protocol.json',
                    protocol_sha256=settings['protocol_sha256'],
                    initial_method_agent=initial_agent, agent_changes=changed,
                    source_parameter_provenance=deepcopy((transferred or base)['provenance']),
                    published_ogbench_scalar_tuning=family_tuning(method, task['id']),
                    published_tuning_source=FQL_TABLE if family_tuning(method, task['id']) else None,
                    pointmaze_transfer_anchor=transferred if transferred else None,
                    interpretation=protocol['interpretation']))
                artifacts[config_path] = resolved['config']
                artifacts[provenance_path] = provenance
                jobs.append(dict(id=identifier, config_path=str(config_path),
                    provenance_path=str(provenance_path), output=str(output), method=method,
                    task=task['id'], seed=seed, suite=task['suite'], interpreter=interpreter,
                    steps=steps, config_hash=resolved['config_hash'], condition_hash=resolved['condition_hash'],
                    status='pending', dataset=task['dataset'], dataset_sha256=task['dataset_sha256']))
                if action_chunk_length > 1: jobs[-1]['action_chunk_length'] = h
    try:
        git_commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        git_commit = None
    plan = dict(schema_version=1, name=protocol['name'],
                created_at_utc=datetime.now(timezone.utc).isoformat(),
                scientific_status=protocol['scientific_status'], study_root=str(study_root),
                source_root=str(source_root), preparation_git_commit=git_commit,
                protocol=protocol, settings=settings, settings_hash=config_hash(settings),
                methods=methods, seeds=seeds, tasks=tasks, jobs=jobs,
                job_count=len(jobs), status='prepared_not_started')
    return plan, artifacts


from doublemdp.experiments.storage import write_plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study-root', type=Path, required=True)
    parser.add_argument('--source-root', type=Path, default=ROOT)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0])
    parser.add_argument('--ogbench-steps', type=int, default=100000)
    parser.add_argument('--toy-steps', type=int, default=100000)
    parser.add_argument('--task-selection-seed', type=int, default=20261103)
    parser.add_argument('--eval-episodes', type=int, default=30)
    parser.add_argument('--dataset-dir', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--toy-dir', type=Path, default=DEFAULT_TOYS)
    parser.add_argument('--record-video', action='store_true')
    parser.add_argument('--action-chunk-length', '--h', type=int, choices=[1, 5], default=1)
    parser.add_argument('--jax-python', default=JAX)
    parser.add_argument('--torch-python', default=TORCH)
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS),
                        help='Defaults to all registered methods; subsets are explicit partial comparisons')
    args = parser.parse_args()
    plan = write_plan(*build_plan(**vars(args)))
    print(json.dumps(dict(status=plan['status'], plan=str(Path(plan['study_root']) / 'plan.json'),
                          jobs=plan['job_count'], tasks=[t['id'] for t in plan['tasks']],
                          seeds=plan['seeds'], scientific_status=plan['scientific_status']), indent=2))


if __name__ == '__main__':
    main()
