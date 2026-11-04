import json
from pathlib import Path

import pytest

from doublemdp.experiments.presets.fast import (
    PROTOCOL_PATH, budget_adaptation, build_plan, family_tuning,
    selected_tasks, write_plan,
)
from doublemdp.experiments.selection import SelectionTracker
from doublemdp.registry import METHODS


def tiny_fixed_inputs(tmp_path):
    protocol = json.loads(PROTOCOL_PATH.read_text())
    og = tmp_path / 'ogbench'
    toy = tmp_path / 'toys'
    og.mkdir()
    toy.mkdir()
    for row in protocol['ogbench_strata']:
        (og / (row['dataset'] + '.npz')).write_bytes(row['dataset'].encode())
    for name in protocol['toy_datasets'].values():
        (toy / name).write_bytes(name.encode())
    return og, toy


def test_task_selection_is_fixed_stratified_and_score_independent(tmp_path):
    protocol = json.loads(PROTOCOL_PATH.read_text())
    tasks = selected_tasks(protocol, 20261103, tmp_path, tmp_path)
    assert tasks == selected_tasks(protocol, 20261103, tmp_path, tmp_path)
    assert len(tasks) == 7
    assert [t['suite'] for t in tasks] == ['ogbench'] * 4 + ['toy'] * 3
    assert len({t['dataset'] for t in tasks}) == 7
    assert all(t['task_number'] in range(1, 6) for t in tasks[:4])
    assert [t['id'] for t in tasks[:4]] != [
        t['id'] for t in selected_tasks(protocol, 7, tmp_path, tmp_path)[:4]]


def test_total_bdpo_budget_includes_pretraining_and_nonzero_actor_phase():
    adapted = budget_adaptation('bdpo', {'batch_size': 256}, 100000)
    assert adapted['pretrain_steps'] == 50000
    assert adapted['train_steps'] == 50000
    assert adapted['warmup_steps'] == 1250
    assert adapted['pretrain_steps'] + adapted['train_steps'] == 100000
    assert adapted['diffusion']['actor']['lr_decay_steps'] == 50000
    assert family_tuning('idql', 'ogbench:scene-play-singletask-task3-v0') == {
        'N': 32, 'critic_hyperparam': .9, 'critic_hidden_dims': [256, 256]}
    assert family_tuning('rebrac', 'ogbench:cube-double-play-singletask-task3-v0')['critic_bc_coef'] == 0


def test_complete_matrix_common_budget_and_only_final_evaluation(tmp_path):
    og, toy = tiny_fixed_inputs(tmp_path)
    plan, artifacts = build_plan(study_root=tmp_path / 'study', dataset_dir=og, toy_dir=toy)
    assert plan['job_count'] == 7 * len(METHODS)
    assert set(j['method'] for j in plan['jobs']) == set(METHODS)
    for job in plan['jobs']:
        cfg = artifacts[Path(job['config_path'])]
        assert cfg['profile'] == 'controlled_comparison'
        assert cfg['strict_offline']
        assert cfg['steps'] == cfg['eval_interval'] == 100000
        assert cfg['protocol']['training_steps'] == 100000
        assert cfg['protocol']['eval_interval'] == 100000
        assert not ({'source_loop', 'evaluation_candidate_sweep', 'evaluation_step_offset'}
                    & cfg['protocol'].keys())
        assert 'benchmark_protocol' not in cfg
        assert cfg['batch_size'] == 256
        assert cfg['eval_episodes'] == 30
        assert cfg['metadata']['action_chunk_length'] == 1
        assert cfg['agent'].get('h', 1) == cfg['agent'].get('horizon_length', 1) == 1
        tracker = SelectionTracker(cfg)
        assert not tracker.evaluation_requests(1)
        assert not tracker.evaluation_requests(50000)
        assert len(tracker.evaluation_requests(100000)) == 1
        assert cfg['development'] is None
        assert not cfg['record_video']
        assert Path(job['provenance_path']) in artifacts
        if job['suite'] == 'ogbench':
            assert cfg['data_options']['protocol_version'] == '1.2.0'
            assert cfg['protocol']['benchmark_version'] == '1.2.0'
        else:
            assert cfg['data']['id'] == ''
            assert cfg['data']['canonical_task_id'] == job['task']
    assert not (tmp_path / 'study').exists()


def test_two_seeds_share_condition_and_heldout_episodes(tmp_path):
    og, toy = tiny_fixed_inputs(tmp_path)
    plan, artifacts = build_plan(study_root=tmp_path / 'study', dataset_dir=og,
                                toy_dir=toy, seeds=[0, 1], methods=['bdpo', 'idql'])
    for first, second in zip(plan['jobs'][::2], plan['jobs'][1::2]):
        assert first['condition_hash'] == second['condition_hash']
        cfg1, cfg2 = (artifacts[Path(j['config_path'])] for j in (first, second))
        assert cfg1['evaluation_seed'] == cfg2['evaluation_seed']
        assert cfg1['seed'] != cfg2['seed']


def test_existing_plan_is_immutable_and_preparation_is_idempotent(tmp_path):
    og, toy = tiny_fixed_inputs(tmp_path)
    kwargs = dict(study_root=tmp_path / 'study', dataset_dir=og, toy_dir=toy, methods=['bc'])
    first = write_plan(*build_plan(**kwargs))
    assert write_plan(*build_plan(**kwargs)) == first
    with pytest.raises(ValueError, match='different settings'):
        write_plan(*build_plan(**kwargs, ogbench_steps=200000))
    path = Path(first['jobs'][0]['config_path'])
    config = json.loads(path.read_text())
    config['steps'] = 1
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match='changed or is missing'):
        write_plan(*build_plan(**kwargs))


def test_missing_input_never_leaves_partially_prepared_study(tmp_path):
    with pytest.raises(FileNotFoundError, match='no implicit download'):
        build_plan(study_root=tmp_path / 'study', dataset_dir=tmp_path, toy_dir=tmp_path)
    assert not (tmp_path / 'study').exists()


def test_h5_two_seed_matrix_has_real_macro_targets_and_bandit_exception(tmp_path):
    from doublemdp.train import validate_config
    og, toy = tiny_fixed_inputs(tmp_path)
    plan, artifacts = build_plan(study_root=tmp_path/'h5', dataset_dir=og, toy_dir=toy,
                                seeds=[0, 1], action_chunk_length=5, record_video=True)
    assert len(plan['jobs']) == 7 * len(METHODS) * 2
    for job in plan['jobs']:
        cfg = artifacts[Path(job['config_path'])]
        validate_config(cfg)
        assert cfg['record_video'] and cfg['video_selection'] == 'first_episode'
        assert cfg['protocol']['seeds'] == [0, 1]
        if job['task'] == 'toy:bandit3d':
            assert cfg['metadata']['action_chunk_length'] == 1
            assert 'action_chunk_port' not in cfg
        else:
            assert cfg['metadata']['action_chunk_length'] == 5
            chunk = cfg['action_chunk_port']
            assert chunk['horizon'] == 5
            assert chunk['macro_discount'] == pytest.approx(chunk['primitive_discount']**5)
            if job['method'] != 'bc':
                agent = cfg['agent']
                discount = agent.get('discount', agent.get('gamma', agent.get('critic', {}).get('discount')))
                assert discount == chunk['macro_discount']


def test_generated_toy_configs_construct_evaluation_from_saved_dataset_metadata(tmp_path):
    import numpy as np
    from doublemdp.data import OfflineDataset, save_dataset
    from doublemdp.evaluate import _make_evaluation_env
    from doublemdp.toys.datasets import bandit_data, navigation_data

    og, toy = tiny_fixed_inputs(tmp_path)
    protocol = json.loads(PROTOCOL_PATH.read_text())
    for name, filename in protocol['toy_datasets'].items():
        arrays, metadata = (bandit_data(count=30, seed=7) if name == 'bandit3d' else
                            navigation_data(dimension=2 if name == 'complex_maze2d' else 3,
                                            trajectories=2, seed=7))
        save_dataset(toy / filename, arrays, metadata)
    plan, artifacts = build_plan(study_root=tmp_path / 'study', dataset_dir=og,
                                toy_dir=toy, methods=['bc'])
    for job in plan['jobs']:
        if job['suite'] != 'toy':
            continue
        config = artifacts[Path(job['config_path'])]
        source = OfflineDataset.load(config['dataset'])
        env = _make_evaluation_env(config, source.metadata)
        try:
            observation, _ = env.reset(seed=config['evaluation_seed'])
            assert np.asarray(observation).shape == source.arrays['observations'].shape[1:]
            env.step(np.zeros(env.action_space.shape, dtype=np.float32))
        finally:
            env.close()
