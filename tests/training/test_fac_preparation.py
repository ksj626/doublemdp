"""FAC's frozen-density phase is resumable and separate from AC training."""
import copy
import shutil
import numpy as np
import pytest

from doublemdp.data import OfflineDataset
from doublemdp.training.fac import FACPreparation
from doublemdp.training.runner import create_agent, serialize_agent, restore_agent


def source():
    rng = np.random.RandomState(31)
    size = 24
    terminals = np.zeros(size, np.float32)
    terminals[[7, 15, 23]] = 1
    return OfflineDataset(dict(observations=rng.normal(size=(size, 2)),
        next_observations=rng.normal(size=(size, 2)),
        actions=np.tanh(rng.normal(size=(size, 2))), rewards=rng.normal(size=size),
        masks=1-terminals, terminals=terminals), seed=7)


def config(horizon):
    cfg = dict(method='fac', seed=11, batch_size=4, profile='controlled_comparison',
        log_interval=1, data=dict(modality='state'), agent=dict(
            actor_hidden_dims=[8, 8], value_hidden_dims=[8, 8], bc_hidden_dims=[8, 8],
            flow_steps=2, num_critics=2, bc_pretrain_steps=2, bc_batch_size=4,
            density_batch_size=8, logp_method='hutch-rade', logp_hutch_probes=2,
            discount=.99**horizon))
    if horizon > 1:
        cfg['action_chunk_port'] = dict(horizon=horizon, primitive_discount=.99)
    return cfg


@pytest.mark.parametrize('horizon', [1, 5])
def test_frozen_density_cache_resume_and_ac_do_not_update_behavior(tmp_path, horizon):
    import jax
    cfg = config(horizon)
    data = source()
    agent = create_agent(cfg, data)
    prep = FACPreparation(tmp_path/'original', data, agent, cfg)
    for _ in range(3):
        agent, _, _ = prep.advance(agent)
    assert int(agent.pretraining_updates) == 2 and int(agent.updates) == 0
    assert prep.phase == 'density_cache' and prep.cursor == 8
    saved = copy.deepcopy(dict(agent=serialize_agent(agent, 'fac'), sampler=data.state_dict(), preparation=prep.state_dict()))
    restored_root = tmp_path/'restored'
    shutil.copytree(tmp_path/'original', restored_root)
    rng_before = np.asarray(agent.rng).copy()
    while not prep.ready:
        agent, _, _ = prep.advance(agent)
    expected_cache = np.asarray(prep.cache).copy()
    np.testing.assert_array_equal(agent.rng, rng_before)

    other_data = source()
    other_data.load_state_dict(saved['sampler'])
    restored = restore_agent(saved['agent'], 'fac', other_data)
    resumed = FACPreparation(restored_root, other_data, restored, cfg, saved['preparation'])
    while not resumed.ready:
        restored, _, _ = resumed.advance(restored)
    np.testing.assert_array_equal(resumed.cache, expected_cache)
    assert resumed.minimum == prep.minimum
    batch, other = prep.sample_batch(), resumed.sample_batch()
    for key in batch:
        np.testing.assert_array_equal(batch[key], other[key])
    before = jax.tree_util.tree_leaves((agent.base if horizon > 1 else agent).native.bc_network)
    agent, metrics = agent.update(batch)
    restored, restored_metrics = restored.update(other)
    after = jax.tree_util.tree_leaves((agent.base if horizon > 1 else agent).native.bc_network)
    for left, right in zip(before, after):
        np.testing.assert_array_equal(left, right)
    for key in metrics:
        np.testing.assert_array_equal(metrics[key], restored_metrics[key])
    assert int(agent.updates) == 1 and int(agent.pretraining_updates) == 2
    assert np.isfinite(list(metrics.values())).all()


def test_source_epoch_budget_uses_dataset_size_and_not_ac_budget(tmp_path):
    cfg = config(1)
    cfg['agent'].update(bc_pretrain_steps=None, epoch_flow_proxy=3, bc_batch_size=5)
    data = source()
    agent = create_agent(cfg, data)
    prep = FACPreparation(tmp_path, data, agent, cfg)
    assert prep.bc_steps == 3*5  # ceil(24/5) updates per author-defined epoch.
    assert int(agent.updates) == 0


def test_global_shard_chunks_use_global_cache_keys_and_local_boundaries(tmp_path):
    from types import SimpleNamespace
    from doublemdp.agents.common.chunk import macro_candidates
    flat = source()
    children = [OfflineDataset({key: value[a:b] for key, value in flat.arrays.items()})
                for a, b in ((0, 16), (16, 24))]
    class Shards:
        offsets = np.array([0, 16, 24])
        sampling_schedule = 'global_uniform'
        rng = flat.rng
        digest = flat.digest
        def __len__(self): return len(flat)
        def _open(self, index): return children[index]
        def read(self, indices): return flat.read(indices)
    cfg = config(5)
    base = SimpleNamespace(config=dict(cfg['agent'], epoch_flow_proxy=250),
                           observation_spec=None, pretraining_updates=0)
    agent = SimpleNamespace(chunk_port=True, base=base, horizon=5, primitive_discount=.99)
    prep = FACPreparation(tmp_path, Shards(), agent, cfg)
    indices = np.array([17, 3, 23, 7, 18, 8])
    expected, eligible = macro_candidates(flat, indices, 5, .99)
    actual, actual_eligible = prep._candidates(indices)
    np.testing.assert_array_equal(actual_eligible, eligible)
    for key in expected:
        np.testing.assert_array_equal(actual[key], expected[key])
    prep.source.sampling_schedule = 'source_cyclic'
    with pytest.raises(ValueError, match='source_cyclic'):
        FACPreparation(tmp_path/'cyclic', prep.source, agent, cfg)


@pytest.mark.parametrize('interrupt_phase', ['behavior_pretraining', 'density_cache'])
def test_runner_resumes_preparation_before_ac_budget(tmp_path, monkeypatch, interrupt_phase):
    import json
    import signal
    import jax
    from doublemdp.data import save_dataset
    from doublemdp.logging import load_checkpoint
    from doublemdp.training.runner import run
    path = tmp_path/'data.npz'
    save_dataset(path, source().arrays, {'kind': 'fac-preparation-test'})
    cfg = config(1)
    cfg.update(profile='toy_diagnostic', env='unused', dataset=str(path), steps=2,
        skip_evaluation=True, diagnostics=dict(enabled=False), save_interval=1,
        eval_interval=2, strict_offline=True)
    run(dict(cfg, output=str(tmp_path/'full')))
    original = FACPreparation.advance
    def interrupt(self, agent):
        result = original(self, agent)
        if self.phase == interrupt_phase:
            signal.raise_signal(signal.SIGTERM)
        return result
    monkeypatch.setattr(FACPreparation, 'advance', interrupt)
    resumed_config = dict(cfg, output=str(tmp_path/'resumed'))
    run(resumed_config)
    paused = json.loads((tmp_path/'resumed/status.json').read_text())
    assert paused['status'] == 'paused' and paused['step'] == 0
    assert paused['preparation']['phase'] == interrupt_phase
    monkeypatch.setattr(FACPreparation, 'advance', original)
    run(resumed_config, str(tmp_path/'resumed/checkpoint.pkl'))
    full = load_checkpoint(tmp_path/'full/checkpoint.pkl')
    resumed = load_checkpoint(tmp_path/'resumed/checkpoint.pkl')
    for name in ('agent', 'sampler', 'accounting', 'fac_preparation'):
        for left, right in zip(jax.tree_util.tree_leaves(full[name]), jax.tree_util.tree_leaves(resumed[name])):
            np.testing.assert_array_equal(left, right)
    assert full['step'] == resumed['step'] == 2
    assert resumed['accounting']['pretraining_updates'] == 2
    assert resumed['accounting']['behavior_updates'] == 2
    assert resumed['accounting']['critic_updates'] == resumed['accounting']['actor_updates'] == 2
