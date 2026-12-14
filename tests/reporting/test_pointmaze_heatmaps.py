"""Spatial plots must depict each actual policy and its online inner values."""
import json
import pickle
import random
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from doublemdp.agents.flow.fin.agent import FINAgent
from doublemdp.visualization.pointmaze import enabled, grid, options, sample_values, write_pointmaze_heatmaps


def agent(horizon=1, observation_dim=2):
    return FINAgent.create(17, np.zeros((2, observation_dim), np.float32),
        np.zeros((2, 2), np.float32), dict(actor_hidden_dims=(8,), value_hidden_dims=(8,),
        flow_steps=3, num_qs=2, best_of_n=3, horizon_length=horizon,
        action_chunking=horizon > 1))


def other_agent(method, horizon=1, *, common=False, mode='native'):
    from doublemdp.agents.flow.adapters import QFlowAgent, QFlowAdvancedAgent
    from doublemdp.agents.flow.rql.agent import RQLAgent
    from doublemdp.agents.common.chunk import ChunkAgent
    cfg = dict(actor_hidden_dims=(8,), value_hidden_dims=(8,), flow_steps=3,
               target_learning={'mode': mode})
    obs = np.zeros((2, 2), np.float32)
    actions = np.zeros((2, 2*horizon if common else 2), np.float32)
    if method == 'rql':
        cfg.update(h=1 if common else horizon, batch_size=4, ensemble_ct=2)
        model = RQLAgent.create(17, obs, actions, cfg)
    else:
        cfg.update(num_qs=2, num_ensembles=2, best_of_n=3, use_time_embed=not common,
                   time_embed_dim=8, horizon_length=1 if common else horizon,
                   action_chunking=not common and horizon > 1)
        model = (QFlowAdvancedAgent if method == 'qflow_advanced' else QFlowAgent).create(17, obs, actions, cfg)
    # Distinguish the networks the diagnostic must use from the other heads.
    import flax
    network = model.network
    params = flax.core.unfreeze(network.params)
    target = 'modules_target_value' if method == 'rql' else 'modules_target_tc_critic'
    if target in params:
        params[target] = jax.tree_util.tree_map(jnp.zeros_like, params[target])
    if method == 'rql':
        params['modules_actor'] = jax.tree_util.tree_map(jnp.zeros_like, params['modules_actor'])
        model = model.replace(network=network.replace(params=params))
    else:
        model = model.replace(native=model.native.replace(network=network.replace(params=params)))
    return ChunkAgent(model, method, horizon, 2, .99) if common else model


@pytest.mark.parametrize('method,horizon,common,mode', [
    ('qflow', 1, False, 'native'), ('qflow', 5, True, 'online'),
    ('qflow_advanced', 5, False, 'native'),
    ('rql', 1, False, 'native'), ('rql', 5, False, 'native'), ('rql', 5, True, 'online'),
])
def test_qflow_and_rql_use_deployed_paths_and_online_inner_head(method, horizon, common, mode):
    model = other_agent(method, horizon, common=common, mode=mode)
    base = model.base if common else model
    obs = np.array([[.2, -.4], [1., .5]], np.float32)
    before = pickle.dumps(base.state_dict())
    result = sample_values(model, obs, seed=29, samples=2, batch_size=2)
    assert result['actions'].shape == (3, 2, 2, 2*horizon)
    for row, observation in enumerate(obs):
        for draw in range(2):
            key = jnp.asarray(result['sample_keys'][row, draw])
            trace = base.sample_trace(observation, key)
            selected = 0 if method == 'rql' else int(trace['selected_index'])
            latents = np.asarray(trace['latents'])[:, selected]
            endpoint = np.asarray(base.sample_actions(observation, seed=key)).reshape(-1)
            expected = np.stack([latents[0], (latents[1]+latents[2])/2, endpoint])
            np.testing.assert_allclose(result['actions'][:, row, draw], expected, atol=3e-6, rtol=3e-6)
            if method == 'rql':
                # Training actor was zeroed; evaluation still follows EMA actor.
                online_trace = base.sample_trace(observation, key, temperature=1.)
                online_middle = np.asarray(online_trace['latents'])[1:3, 0].mean(0)
                assert not np.allclose(expected[1], online_middle)  # Endpoint clipping can hide actor differences.
            for index, time in enumerate([0., .5, 1.]):
                states = jnp.asarray(observation[None])
                action = jnp.asarray(expected[index:index+1])
                times = jnp.array([[time]])
                if method == 'rql':
                    heads = base.network.select('value')(jnp.concatenate([states, action, times], -1))
                else:
                    heads = base.network.select('tc_critic')(states, action, base.native._get_time_features(times))
                np.testing.assert_allclose(result['q_samples'][index, row, draw], np.asarray(heads).mean(), atol=3e-6, rtol=3e-6)
    assert pickle.dumps(base.state_dict()) == before
    alternate = sample_values(model, obs, seed=29, samples=2, batch_size=1)
    np.testing.assert_array_equal(result['sample_keys'], alternate['sample_keys'])
    np.testing.assert_allclose(result['values'], alternate['values'], atol=3e-6, rtol=3e-6)


def snapshot(*, frames=1, goal_conditioned=False):
    return dict(maze_map=np.array([[1, 1, 1, 1], [1, 0, 0, 1], [1, 1, 1, 1]], np.int8),
        maze_unit=4., offset_xy=np.array([4., 4.], np.float32), maze_type='test',
        goal_xy=np.array([4., 0.], np.float32),
        goal_observation=np.tile(np.array([4., 0.], np.float32), frames),
        goal_conditioned=goal_conditioned, oracle_goal=False, frame_stack=frames,
        position=np.zeros(2, np.float32), point_radius=.2, goal_radius=1., task_id=1,
        teleports=None)


@pytest.mark.parametrize('horizon', [1, 5])
def test_values_follow_native_selected_chain_at_exact_times_and_preserve_agent(horizon):
    model = agent(horizon)
    observations = np.array([[0., 0.], [1., -.5], [2., 1.]], np.float32)
    saved = pickle.dumps(model.state_dict())
    result = sample_values(model, observations, seed=29, samples=3, batch_size=2)
    np.testing.assert_array_equal(result['times'], [0., .5, 1.])
    assert result['actions'].shape == (3, 3, 3, 2*horizon)
    expected_actions = np.empty_like(result['actions'])
    expected_q = np.empty_like(result['q_samples'])
    # Source traces independently preserve native draw shape, Euler integration,
    # and endpoint best-of-N selection. Odd F=3 requires evaluating the middle
    # of the second Euler interval, not rounding .5 onto the timestep grid.
    for row, observation in enumerate(observations):
        for draw in range(3):
            key = jnp.asarray(result['sample_keys'][row, draw])
            trace = model.sample_trace(observation, key)
            selected = int(trace['selected_index'])
            latents = np.asarray(trace['latents'])[:, selected]
            chosen = np.stack([latents[0], (latents[1]+latents[2])/2,
                               np.asarray(trace['actions']).reshape(-1)])
            expected_actions[:, row, draw] = chosen
            np.testing.assert_allclose(chosen[-1], np.asarray(model.sample_actions(observation, key)).reshape(-1),
                                       rtol=3e-6, atol=3e-6)
            for index, time in enumerate([0., .5, 1.]):
                expected_q[index, row, draw] = np.asarray(model.network.select('critic')(
                    jnp.asarray(observation), jnp.asarray(chosen[index]), jnp.array([time]))).mean()
    np.testing.assert_allclose(result['actions'], expected_actions, rtol=3e-6, atol=3e-6)
    np.testing.assert_allclose(result['q_samples'], expected_q, rtol=3e-6, atol=3e-6)
    np.testing.assert_allclose(result['values'], expected_q.mean(-1), rtol=3e-6, atol=3e-6)
    np.testing.assert_allclose(result['value_se'], expected_q.std(-1, ddof=1)/np.sqrt(3), rtol=3e-6, atol=3e-6)
    assert np.abs(result['actions'][0]).max() > 1  # Gaussian latents stay unclipped.
    assert np.abs(result['actions'][-1]).max() <= 1
    assert pickle.dumps(model.state_dict()) == saved

    # Diagnostic batch size changes memory use, never the Monte Carlo samples.
    other = sample_values(model, observations, seed=29, samples=3, batch_size=3)
    np.testing.assert_array_equal(other['sample_keys'], result['sample_keys'])
    for name in ('actions', 'values', 'q_samples', 'value_se',
                 'action_gradients', 'gradients', 'gradient_se'):
        np.testing.assert_allclose(other[name], result[name], rtol=3e-6, atol=3e-6)


@pytest.mark.parametrize('method', ['fin', 'qflow', 'rql'])
def test_action_gradients_match_finite_differences_at_all_times_and_first_chunk_action(method):
    model = agent(5) if method == 'fin' else other_agent(method, 5, common=method == 'qflow')
    base = model.base if getattr(model, 'chunk_port', False) else model
    observations = np.array([[.2, -.4], [1., .5]], np.float32)
    result = sample_values(model, observations, seed=29, samples=3, batch_size=2)
    gradients = result['action_gradients']
    assert gradients.shape == result['actions'].shape == (3, 2, 3, 10)
    np.testing.assert_allclose(result['gradients'], gradients[..., :2].mean(2), atol=3e-6, rtol=3e-6)
    np.testing.assert_allclose(result['gradient_se'],
        gradients[..., :2].std(2, ddof=1)/np.sqrt(3), atol=3e-6, rtol=3e-6)
    # Perturb the critic input itself, holding state, flow time, candidate
    # selection and all remaining chunk coordinates fixed. At k=1 perturb
    # even saturated actions beyond [-1,1]: the clip Jacobian is not wanted.
    epsilon = 2e-3
    basis = jnp.eye(10)*epsilon
    for index, time in enumerate([0., .5, 1.]):
        action = jnp.asarray(result['actions'][index, 0, 0])
        perturbed = jnp.concatenate([action+basis, action-basis])
        states = jnp.repeat(jnp.asarray(observations[:1]), 20, axis=0)
        times = jnp.full((20, 1), time)
        if method == 'rql':
            heads = base.network.select('value')(jnp.concatenate([states, perturbed, times], -1))
        elif method == 'qflow':
            heads = base.network.select('tc_critic')(states, perturbed, base.native._get_time_features(times))
        else:
            heads = base.network.select('critic')(states, perturbed, times)
        values = np.asarray(heads.mean(0))
        finite_difference = (values[:10]-values[10:])/(2*epsilon)
        np.testing.assert_allclose(gradients[index, 0, 0], finite_difference, rtol=2e-2, atol=3e-4)
    saturated = np.abs(result['actions'][-1]) == 1
    assert saturated.any()
    assert np.max(np.abs(gradients[-1][saturated])) > 1e-5
    single = sample_values(model, observations[:1], seed=29, samples=1, batch_size=1)
    np.testing.assert_array_equal(single['gradient_se'], np.zeros((3, 1, 2)))


def test_grid_uses_world_coordinates_wall_clearance_and_fixed_stacked_goal():
    layout = snapshot(frames=2, goal_conditioned=True)
    x, y, free, observations = grid(layout, 24)
    xx, yy = np.meshgrid(x, y)
    positions = np.stack([xx[free], yy[free]], axis=-1)
    assert free.shape == (len(y), len(x)) and free.any() and not free.all()
    np.testing.assert_allclose(observations[:, :4], np.tile(positions, (1, 2)))
    np.testing.assert_array_equal(observations[:, 4:], np.tile(layout['goal_observation'], (free.sum(), 1)))
    # The only free corridor spans x=(-2,6), y=(-2,2), inset by the point radius.
    assert np.all(positions[:, 0] >= -1.8) and np.all(positions[:, 0] <= 5.8)
    assert np.all(positions[:, 1] >= -1.8) and np.all(positions[:, 1] <= 1.8)
    for row, col in zip(*np.nonzero(free)):
        i = int(np.floor((y[row]+4)/4+.5))
        j = int(np.floor((x[col]+4)/4+.5))
        assert layout['maze_map'][i, j] == 0


def test_heatmap_scope_excludes_other_agents_tasks_images_and_explicit_disable():
    cfg = dict(method='fin', output='/unused', data={'id': 'ogbench:pointmaze-medium-navigate-singletask-task1-v0', 'modality': 'state'})
    assert enabled(cfg, {})
    assert enabled(dict(cfg, method='qflow'), {})
    assert enabled(dict(cfg, method='rql'), {})
    assert not enabled(dict(cfg, method='fbrac'), {})
    assert not enabled(dict(cfg, data={'id': 'toy:complex_maze2d'}), {})
    assert not enabled(dict(cfg, data={'id': 'ogbench:antmaze-medium-navigate-v0'}), {})
    assert not enabled(dict(cfg, data={'id': 'ogbench:visual-pointmaze-medium-navigate-v0', 'modality': 'image'}), {})
    assert not enabled(dict(cfg, visualization={'pointmaze': {'enabled': False}}), {})


@pytest.mark.parametrize('method', ['fin', 'qflow', 'rql'])
def test_saved_maps_include_normalized_inputs_and_fixed_noise_without_rng_mutation(tmp_path, monkeypatch, method):
    from matplotlib.axes import Axes
    from gymnasium.spaces import Box
    quivers = []
    original_quiver = Axes.quiver
    def capture_quiver(ax, *args, **kwargs):
        quivers.append((tuple(np.asarray(arg).copy() for arg in args), dict(kwargs)))
        return original_quiver(ax, *args, **kwargs)
    monkeypatch.setattr(Axes, 'quiver', capture_quiver)
    class Environment:
        action_space = Box(-1., 1., (2,), dtype=np.float32)
        def __init__(self):
            self.action_space.seed(88)
            self.resets = []
        def reset(self, seed=None):
            self.resets.append(seed)
            np.random.uniform(); random.random(); self.action_space.sample()
            return np.zeros(2, np.float32), {}

    env = Environment()
    monkeypatch.setattr('doublemdp.benchmarks.pointmaze.pointmaze_snapshot', lambda _: snapshot())
    model = agent() if method == 'fin' else other_agent(method)
    model_before = pickle.dumps(model.state_dict())
    space_rng = env.action_space._np_random
    before = pickle.dumps((np.random.get_state(), random.getstate(), space_rng.bit_generator.state))
    config = dict(method=method, seed=4, output=str(tmp_path), evaluation_seed=31,
        data={'id': 'ogbench:pointmaze-medium-navigate-singletask-task1-v0', 'modality': 'state'},
        visualization={'pointmaze': dict(resolution=12, samples=2, batch_size=8, seed=19)})
    metadata = dict(observation_normalization=dict(mean=[1., -.5], std=[2., 3.]))
    outputs = [write_pointmaze_heatmaps(model, config, metadata, step, env) for step in [1, 7]]
    assert len(quivers) == 6
    assert env.resets == [31, 31]
    assert env.action_space._np_random is space_rng
    assert before == pickle.dumps((np.random.get_state(), random.getstate(), space_rng.bit_generator.state))
    assert pickle.dumps(model.state_dict()) == model_before
    for checkpoint, (step, result) in enumerate(zip([1, 7], outputs)):
        folder = tmp_path/'visualization'/'pointmaze'/f'step_{step:09d}'
        assert Path(result['directory']) == folder
        assert {path.name for path in folder.glob('*.png')} == {'k_0.png', 'k_0.5.png', 'k_1.png'}
        for image in result['heatmaps']:
            assert Path(image).read_bytes().startswith(b'\x89PNG\r\n\x1a\n')
        saved = json.loads((folder/'metadata.json').read_text())
        assert saved['method'] == method
        assert saved['value_network'] == {'fin': 'critic', 'qflow': 'tc_critic', 'rql': 'value'}[method]
        assert saved['actor_network'] == {'fin': 'actor_flow', 'qflow': 'actor_bc_flow', 'rql': 'target_actor'}[method]
        assert saved['step'] == step and saved['times'] == [0., .5, 1.]
        assert saved['settings']['seed'] == 19 and saved['evaluation_seed'] == 31
        assert saved['color_limits'][0] < saved['color_limits'][1]
        assert saved['schema_version'] == 2
        assert saved['gradient']['action_coordinates'] == [0, 1]
        assert saved['gradient']['includes_policy_jacobian'] is False
        assert saved['gradient']['includes_clipping_jacobian'] is False
        assert saved['gradient']['arrow_color'] == 'red'
        assert (folder/'index.html').exists()
        with np.load(folder/'values.npz') as data:
            np.testing.assert_allclose(data['observations'],
                (data['raw_observations']-np.array([1., -.5]))/np.array([2., 3.]), rtol=2e-6, atol=2e-6)
            np.testing.assert_allclose(data['values'][:, data['free_mask']], data['q_samples'].mean(-1))
            assert np.isnan(data['values'][:, ~data['free_mask']]).all()
            free = data['free_mask']
            assert data['gradients'].shape == (3, *free.shape, 2)
            np.testing.assert_allclose(data['gradients'][:, free],
                data['action_gradients'][..., :2].mean(2), rtol=3e-6, atol=3e-6)
            np.testing.assert_allclose(data['gradient_se'][:, free],
                data['action_gradients'][..., :2].std(2, ddof=1)/np.sqrt(2), rtol=3e-6, atol=3e-6)
            assert np.isnan(data['gradients'][:, ~free]).all()
            assert np.isnan(data['gradient_se'][:, ~free]).all()
            xx, yy = np.meshgrid(data['x'], data['y'])
            for index in range(3):
                args, kwargs = quivers[checkpoint*3+index]
                np.testing.assert_array_equal(args[0], xx[free])
                np.testing.assert_array_equal(args[1], yy[free])
                np.testing.assert_allclose(args[2], data['gradients'][index, free, 0])
                np.testing.assert_allclose(args[3], data['gradients'][index, free, 1])
                assert kwargs['color'] == 'red'
                assert kwargs['angles'] == 'xy' and kwargs['scale_units'] == 'xy'
                assert kwargs['scale'] > 0
            assert len({quivers[checkpoint*3+i][1]['scale'] for i in range(3)}) == 1
    with np.load(outputs[0]['data']) as first, np.load(outputs[1]['data']) as second:
        for key in ('sample_keys', 'actions', 'values', 'observations',
                    'action_gradients', 'gradients', 'gradient_se'):
            np.testing.assert_array_equal(first[key], second[key])
    gallery = (tmp_path/'visualization'/'pointmaze'/'index.html').read_text()
    assert 'Update 1' in gallery and 'Update 7' in gallery

    # Disabled/irrelevant calls do not reset a simulator or write any files.
    assert write_pointmaze_heatmaps(model, dict(config, method='fql'), metadata, 9, env) is None
    assert env.resets == [31, 31]


def test_gradient_options_validate_arrows_and_stride():
    assert options({})['gradient_arrows'] is True
    assert options({})['gradient_stride'] == 1
    for key, value in [('gradient_arrows', 'false'), ('gradient_stride', 0),
                       ('gradient_stride', 1.5), ('gradient_stride', True)]:
        with pytest.raises(ValueError):
            options({'visualization': {'pointmaze': {key: value}}})
