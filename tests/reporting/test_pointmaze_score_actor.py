"""Compare score and adjoint panels with the actual actor regression targets."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from doublemdp.registry import agent_class
from doublemdp.visualization.pointmaze_score_actor import probe_spec, sample_probe


def create(method, **overrides):
    cfg = dict(actor_hidden_dims=(8,), value_hidden_dims=(8,), num_qs=2, num_ensembles=2,
               flow_steps=4, batch_size=3, guidance_lambda=2., time_embed_dim=8,
               use_time_embed=True, inv_temp=2., diffusion_steps=5, time_dim=8,
               horizon_length=2, action_chunking=True)
    cfg.update(overrides)
    # Standard Q-Flow gets flattened actions from the common chunk adapter.
    cls = agent_class('qflow', 'advanced') if method == 'qflow_advanced' else agent_class(method)
    action_dim = 4 if method == 'qflow' else 2
    return cls.create(9, np.zeros((3, 2), 'f'), np.zeros((3, action_dim), 'f'), cfg)


@pytest.mark.parametrize('method,heads', [('qflow', 2), ('qflow_advanced', 2),
                                         ('qsm_offline_port', 2), ('qflow', 1)])
def test_replay_interpolation_and_signed_matching_target(method, heads):
    agent = create(method, num_ensembles=heads)
    obs = jnp.asarray([.3, -.25])
    replay = jnp.asarray([.3, .7, -.5, .6])
    key = jax.random.PRNGKey(71)
    result = sample_probe(method, agent, obs[None], key[None,None], replay[None,None])
    spec = probe_spec(method, agent)
    z = jax.random.normal(key, replay.shape)
    for i, time in enumerate(spec['times']):
        if method == 'qsm_offline_port':
            t = spec['diffusion_indices'][i]
            alpha = agent.native.alpha_hats[t]
            action = jnp.sqrt(alpha)*replay + jnp.sqrt(1-alpha)*z
            q = agent.network.select('target_critic')
            features = ()
            weight = -2.
            prediction = agent.network.select('actor')(obs[None], action[None], jnp.asarray([[t]]))[0]
        else:
            action = (1-time)*z + time*replay
            q = agent.network.select('tc_critic')
            features = (agent.native._get_time_features(jnp.asarray([[time]])),)
            weight = 1 / (2. + 1e-8)
            prediction = agent.network.select('actor_bc_flow')(
                obs[None], action[None], jnp.asarray([[time]]), is_encoded=True)[0]
        np.testing.assert_allclose(result['input_latents'][0,0,i], action, atol=2e-7)
        np.testing.assert_allclose(result['actions'][0,0,i], prediction, atol=1e-6)
        np.testing.assert_allclose(result['values'][0,0,i], q(obs[None], action[None], *features).mean(), atol=1e-6)

        # Use a training-sized batch, including the upstream single-head squeeze.
        n = agent.config['batch_size']
        states = jnp.broadcast_to(obs, (n, 2))
        batched_features = tuple(jnp.repeat(f, n, axis=0) for f in features)
        score = lambda x: q(states, x, *batched_features).mean(axis=0).sum()
        expected = weight * jax.grad(score)(jnp.tile(action, (n, 1)))[0]
        np.testing.assert_allclose(result['target_corrections'][0,0,i], expected, atol=1e-6)
        baseline = 0. if method == 'qsm_offline_port' else replay - z
        def mse(output, correction):
            return jnp.square(output - (baseline + correction)).mean()
        loss_grad = jax.grad(mse)
        ascent = loss_grad(prediction, 0.) - loss_grad(prediction, expected)
        np.testing.assert_allclose(result['gradients'][0,0,i], ascent, atol=1e-6)


@pytest.mark.parametrize('residual', [False, True])
def test_qam_endpoint_and_transport_match_native_adjoint_objective(residual):
    agent = create('qam', target_actor=True, use_target_grad=False, residual=residual, clip_adj=True)
    obs = jnp.asarray([[.3, -.25]])
    key = jax.random.PRNGKey(43)
    result = sample_probe('qam', agent, obs, key[None,None], None)
    native = agent.native
    xs, adjs, ts, _ = native.adj_matching(obs, key)
    slow = agent.network.select('target_actor_slow')
    h = 1 / agent.config['flow_steps']
    endpoint = jnp.clip(xs[-1] + h * slow(obs, xs[-1], ts[-1]), -1., 1.)
    expected_q = agent.network.select('critic')(obs, endpoint).mean()
    np.testing.assert_allclose(result['values'][0,0], jnp.repeat(expected_q, 3), atol=1e-6)
    indices = [0, 2, 3]
    np.testing.assert_allclose(result['input_latents'][0,0], xs[jnp.asarray(indices),0], atol=1e-6)
    for i, step in enumerate(indices):
        np.testing.assert_allclose(result['query_actions'][0,0,i], endpoint[0], atol=1e-6)
        sigma = jnp.sqrt(2*(1-ts[step]+h)/(ts[step]+h))
        baseline = 0. if residual else slow(obs, xs[step], ts[step])
        fast = agent.network.select('actor_fast')(obs, xs[step], ts[step])
        np.testing.assert_allclose(result['actions'][0,0,i], fast[0], atol=1e-6)
        regression_target = baseline + result['target_corrections'][0,0,i]
        loss_residual = (regression_target - baseline)*2/sigma + sigma*adjs[step]
        np.testing.assert_allclose(loss_residual, 0., atol=1e-6)
        def adjoint_loss(v, adjoint):
            return jnp.square((v - baseline) * 2 / sigma + sigma * adjoint).sum()
        loss_grad = jax.grad(adjoint_loss)
        ascent = loss_grad(fast, 0.) - loss_grad(fast, adjs[step])
        np.testing.assert_allclose(result['gradients'][0,0,i], ascent[0], atol=1e-6)


@pytest.mark.parametrize('method', ['qam', 'qsm_offline_port'])
def test_zero_inverse_temperature_omits_value_guidance(method):
    assert probe_spec(method, create(method, inv_temp=0.)) is None
