"""Spatial sampling, scaling and artifact contracts shared by all actor probes."""
import pickle
from types import SimpleNamespace

import numpy as np

from doublemdp.data import OfflineDataset
from doublemdp.visualization import pointmaze_actor as actor


def source():
    n = 32
    xy = np.random.RandomState(23).uniform(-1, 1, (n, 2)).astype(np.float32)
    done = np.arange(n) % 4 == 3
    return OfflineDataset(dict(observations=xy, next_observations=xy, actions=xy,
                               masks=1 - done, terminals=done, rewards=xy[:, 0]), seed=42)


def test_anchor_positions_honor_normalization_chunk_boundaries_and_source_rng():
    data = source()
    chunk = SimpleNamespace(chunk_port=True, horizon=3, primitive_discount=.99)
    stats = dict(mean=[2, 10], std=[3, .5])
    settings = dict(samples=2, seed=9, replay_pool_size=128)
    raw = np.array([[0, 10], [3, 9]], np.float32)
    state = pickle.dumps(data.state_dict())
    first = actor.replay_anchors(data, chunk, 'fin', raw, {}, {'observation_normalization': stats}, settings)
    assert state == pickle.dumps(data.state_dict())
    idx = first['replay_indices']
    assert np.all(idx // 4 == idx[..., :1] // 4)
    np.testing.assert_array_equal(first['replay_actions'], data.arrays['actions'][idx].reshape(2, 2, 6))
    xy = data.arrays['observations'][idx[..., 0]] * stats['std'] + stats['mean']
    np.testing.assert_allclose(first['replay_xy'], xy)
    np.testing.assert_allclose(first['replay_distances'], np.linalg.norm(raw[:, None] - xy, axis=-1))
    data.sample(8)
    second = actor.replay_anchors(data, chunk, 'fin', raw, {}, {'observation_normalization': stats}, settings)
    np.testing.assert_array_equal(idx, second['replay_indices'])


def test_probe_batch_scale_includes_every_real_row_and_is_independent_of_block_size():
    class Provider:
        @staticmethod
        def sample_probe(method, base, obs, keys, anchors):
            q = np.broadcast_to(obs[:, None, :1], keys.shape[:2]+(1,))
            return dict(actions=np.zeros(q.shape+(2,)), values=q, gradients=np.ones(q.shape+(2,)),
                        normalizer=abs(q[..., 0]))
    settings = dict(seed=10, samples=3, batch_size=3)
    obs = np.arange(1, 6, dtype=np.float32)[:, None]
    arrays = actor.sample_signals(Provider, 'test', None, obs, settings, None)
    np.testing.assert_allclose(arrays['gradients'], 1 / obs.mean())
    alt = actor.sample_signals(Provider, 'test', None, obs, dict(settings, batch_size=2), None)
    for key in arrays:
        np.testing.assert_array_equal(arrays[key], alt[key])
    assert actor.sample_signals(Provider, 'test', None, obs*0, settings, None) is None


def test_inactive_tasks_and_modes_do_not_open_simulator_or_dataset(tmp_path):
    config = dict(output=str(tmp_path), data={'id': 'ogbench:pointmaze-medium-v0'})
    for method in ('bc', 'mvp', 'ifql', 'idql', 'iql'):
        assert not actor.write_diagnostics(None, dict(config, method=method), {}, 0, None)
    for data in ({'id': 'ogbench:antmaze-medium-v0'}, {'id': 'ogbench:pointmaze-medium-v0', 'modality': 'image'}):
        assert not actor.write_diagnostics(None, dict(config, method='fbrac', data=data), {}, 0, None)
    inactive = dict(config, method='fbrac', visualization={'pointmaze': {'actor_updates': False}})
    assert not actor.write_diagnostics(None, inactive, {}, 0, None)
    assert actor.write_diagnostics(SimpleNamespace(config={'inv_temp': 0.}), dict(config, method='qam'), {}, 0, None) == {}
    assert actor.write_diagnostics(SimpleNamespace(config={}, updates=0), dict(config, method='fac'), {}, 0, None) == {}
    assert not list(tmp_path.iterdir())


def test_gallery_uses_actor_panels_and_archives_the_same_vectors(tmp_path, monkeypatch):
    import json
    from pathlib import Path
    from doublemdp.visualization import pointmaze
    from doublemdp.registry import agent_class
    obs = np.zeros((2, 2), np.float32)
    agent = agent_class('fql').create(4, obs, obs, dict(actor_hidden_dims=(8,), value_hidden_dims=(8,)))
    settings = dict(resolution=5, samples=2, batch_size=3)
    config = dict(method='fql', data={'id': 'ogbench:pointmaze-example'}, output=str(tmp_path),
                  visualization={'pointmaze': settings})
    snapshot = dict(maze_map=np.pad(np.zeros((2, 2), int), 1, constant_values=1),
                    maze_unit=4., offset_xy=[4., 4.], goal_xy=[4., 4.])
    x, y, free, raw = pointmaze.grid(snapshot, settings['resolution'])
    monkeypatch.setattr(pointmaze, 'spatial_grid', lambda *args: (snapshot, x, y, free, raw, raw))
    record = actor.write_diagnostics(agent, config, {}, 17, None)
    assert set(record) == {'pointmaze_actor_gradients'}
    plots = record['pointmaze_actor_gradients']
    spec = json.loads(Path(plots['metadata']).read_text())
    assert spec['times'] == [1.] and spec['method'] == 'fql' and spec['step'] == 17
    assert len(plots['heatmaps']) == 1 and Path(plots['heatmaps'][0]).read_bytes().startswith(b'\x89PNG')
    assert 'step_000000017' in Path(plots['gallery']).read_text()
    assert 'actor_update/index.html' in (Path(plots['gallery']).parent.parent/'index.html').read_text()
    with np.load(plots['data']) as data:
        np.testing.assert_allclose(data['gradients'][:, free], data['action_gradients'][..., :2].mean(2))
        np.testing.assert_allclose(data['values'][:, free], data['q_samples'].mean(2))
        assert np.isnan(data['gradients'][:, ~free]).all()



def test_pointmaze_options_can_be_shared_across_mixed_sweep():
    from doublemdp.experiments.planning import resolved_configuration
    settings = [('visualization.pointmaze.actor_updates', False)]
    task = 'ogbench:pointmaze-medium-navigate-singletask-task1-v0'
    for method, env in [('bc', task), ('fql', 'toy:navigation3d')]:
        cfg = resolved_configuration(method, env, settings=settings)['config']
        assert 'pointmaze' not in cfg.get('visualization', {})
    cfg = resolved_configuration('fql', task, settings=settings)['config']
    assert cfg['visualization']['pointmaze']['actor_updates'] is False
