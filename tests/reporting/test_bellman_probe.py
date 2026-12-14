import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from doublemdp.data import OfflineDataset
from doublemdp.evaluation.bellman import BellmanProbe, current_q, fixed_batch


def dataset():
    n = 12
    masks = np.ones(n, np.float32)
    masks[5] = 0
    terminals = np.zeros(n, np.float32)
    terminals[[5, 11]] = 1
    return OfflineDataset(dict(observations=np.arange(n, dtype=np.float32)[:, None],
        next_observations=np.arange(1, n+1, dtype=np.float32)[:, None],
        actions=np.arange(n, dtype=np.float32)[:, None], rewards=np.ones(n),
        masks=masks, terminals=terminals), seed=19)


def test_fixed_probe_respects_terminals_timeouts_chunks_and_preserves_training_rng():
    data = dataset()
    before = pickle.dumps(data.state_dict())
    global_before = pickle.dumps(np.random.get_state())
    batch = fixed_batch(data, 512, 5, .9, 1729)
    assert pickle.dumps(data.state_dict()) == before
    assert pickle.dumps(np.random.get_state()) == global_before
    starts = batch['source_indices'][:, 0]
    assert not set(range(8, 12)) & set(starts)  # partial timeout chunks are excluded
    for i, start in enumerate(starts):
        steps = min(5, 6-start) if start < 6 else 5
        assert batch['valid_steps'][i] == steps
        assert batch['rewards'][i] == pytest.approx(sum(.9**k for k in range(steps)))
        assert batch['discounts'][i] == pytest.approx(0 if start+steps == 6 else .9**5)
        assert batch['next_observations'][i, 0] == start+steps
        np.testing.assert_array_equal(batch['actions'][i, steps:], 0)
    again = fixed_batch(data, 512, 5, .9, 1729)
    for key in batch:
        np.testing.assert_array_equal(again[key], batch[key])


def test_probe_formula_frozen_samples_and_resume(monkeypatch, tmp_path):
    import doublemdp.evaluation.bellman as module
    import doublemdp.evaluate
    data = dataset()
    agent = SimpleNamespace(config={'discount': .5})
    cfg = dict(method='fql', diagnostics=dict(batch_size=8, seed=13))
    probe = BellmanProbe(tmp_path, data, agent, cfg)
    monkeypatch.setattr(doublemdp.evaluate, 'policy_actions',
        lambda agent, obs, method, seed: np.full((len(obs), 1, 1), seed/100.))
    monkeypatch.setattr(module, 'current_q',
        lambda agent, method, obs, actions: obs[:, 0] + np.asarray(actions).reshape(len(obs), -1)[:, 0])
    batch = probe.batch
    q = batch['observations'][:, 0] + batch['actions'][:, 0]
    next_q = batch['next_observations'][:, 0] + .13
    expected = np.mean((q-batch['rewards']-batch['discounts']*next_q)**2)
    metrics = probe.measure(agent)
    assert metrics['diagnostics/squared_bellman_error'] == pytest.approx(expected)
    assert metrics['diagnostics/q_mean'] == pytest.approx(q.mean())
    data.sample(7)
    resumed = BellmanProbe(tmp_path, data, agent, cfg)
    assert resumed.measure(agent) == metrics
    with pytest.raises(ValueError, match='protocol'):
        BellmanProbe(tmp_path, data, agent, dict(cfg, diagnostics=dict(batch_size=7)))


@pytest.mark.parametrize('method', ['iql', 'rebrac', 'fql', 'fbrac', 'rql', 'adjointer',
                                  'ifql', 'qam', 'qsm_offline_port', 'qflow', 'idql', 'dac', 'bdpo'])
def test_native_online_q_probe_is_finite_and_does_not_modify_agent(method, tmp_path):
    from doublemdp.registry import create
    from doublemdp.train import serialize_agent
    data = dataset()
    data = OfflineDataset(dict(data.arrays, actions=np.repeat(data.arrays['actions'], 2, axis=-1)))
    example = data.read(np.array([0]))
    cfg = dict(hidden_dims=[8, 8], hidden_dim=8, actor_hidden_dims=[8, 8],
               value_hidden_dims=[8, 8], flow_steps=2, ensemble_ct=2, num_qs=2,
               batch_size=8, h=1)
    if method == 'iql':
        cfg = dict(hidden_dims=[8, 8])
    elif method == 'rebrac':
        cfg = dict(hidden_dim=8)
    elif method == 'idql':
        cfg = dict(critic_hidden_dims=[8, 8], actor_num_blocks=1, time_dim=8, N=2, T=2)
    elif method == 'dac':
        cfg = dict(hidden_dims=[8, 8], num_qs=2, num_q_samples=2, num_action_samples=2, T=2, ddim_step=2)
    elif method == 'bdpo':
        from doublemdp.agents.diffusion.bdpo.agent import default_config
        cfg = default_config('smoke')
    elif method in ('ifql', 'qam', 'qsm_offline_port', 'qflow'):
        cfg.update(num_samples=2, best_of_n=2, num_ensembles=2, diffusion_steps=2,
                   time_dim=4, time_embed_dim=4)
    agent = create(method, 3, example['observations'], example['actions'], cfg)
    before = pickle.dumps(serialize_agent(agent, method))
    probe = BellmanProbe(tmp_path, data, agent, dict(method=method, diagnostics=dict(batch_size=4)))
    metrics = probe.measure(agent)
    assert np.isfinite(list(metrics.values())).all()
    assert metrics['diagnostics/squared_bellman_error'] >= 0
    assert pickle.dumps(serialize_agent(agent, method)) == before


def test_rql_probe_uses_online_endpoint_not_target_or_noisy_state():
    class Network:
        def select(self, name):
            assert name == 'value'
            def evaluate(inputs):
                np.testing.assert_array_equal(inputs[:, -1], 1)
                return np.stack([inputs[:, 0], inputs[:, 0]+2])
            return evaluate
    obs = np.array([[3.], [4.]])
    np.testing.assert_array_equal(current_q(SimpleNamespace(network=Network()), 'rql', obs, np.zeros((2, 1))), [4, 5])


def test_report_keeps_target_modes_as_five_distinct_diagnostic_curves(tmp_path):
    import csv
    import json
    from doublemdp.reporting.study import summarize
    modes = ['native', 'online', 'self_regularized', 'functional_regularized', 'crossq']
    jobs = []
    for i, mode in enumerate(modes):
        run = tmp_path / mode
        run.mkdir()
        config = dict(method='fbrac', seed=0, steps=10, agent={'target_learning': {'mode': mode}})
        (run / 'config.json').write_text(json.dumps(config))
        (run / 'metrics.jsonl').write_text(''.join(json.dumps(dict(
            step=step, phase='diagnostic', **{'diagnostics/squared_bellman_error': float(i+step),
                                            'diagnostics/q_mean': float(i-step)}))+'\n' for step in [1, 10]))
        jobs.append(dict(id=mode, method='fbrac', task='toy:navigation3d', seed=0,
                         output=str(run), config_path=str(run / 'config.json'),
                         grid={'agent.target_learning.mode': mode}))
    plan = tmp_path / 'plan.json'
    plan.write_text(json.dumps(dict(jobs=jobs)))
    summarize(plan)
    markup = (tmp_path / 'exports/index.html').read_text()
    assert markup.count('<polyline') == 10  # Five conditions for each of the two diagnostics.
    assert all(f'fbrac [agent.target_learning.mode={mode}] seed 0' in markup for mode in modes)
    with (tmp_path / 'exports/seed_aggregates.csv').open() as stream:
        aggregates = list(csv.DictReader(stream))
    assert len(aggregates) == 5
