"""Regressions for MVP's mean-flow derivative, IVC, and generate-and-select policy."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from doublemdp.agents.flow.mvp.agent import MVPAgent
from doublemdp.experiments.configuration import resolve_config


@pytest.mark.parametrize(('task', 'count'), [
    ('robomimic:lift/mh/low_dim', 16), ('robomimic:square/mh/low_dim', 16),
    ('robomimic:can/mh/low_dim', 16), ('ogbench:cube-double-play-singletask-task3-v0', 32),
    ('ogbench:cube-triple-play-singletask-task4-v0', 32)])
def test_reported_mvp_settings(task, count):
    cfg = resolve_config('mvp', task, 'native_reproduction')['config']
    assert cfg['agent']['actor_num_samples'] == count
    assert cfg['agent']['num_qs'] == 2 and cfg['agent']['horizon_length'] == 5
    assert cfg['protocol']['training_steps'] == 1_000_000 and cfg['eval_interval'] == 5000


def create(**changes):
    cfg = dict(actor_num_samples=4, actor_hidden_dims=(8,), value_hidden_dims=(8,), **changes)
    return MVPAgent.create(13, np.ones((4, 3), 'f'), np.ones((4, 1), 'f'), cfg)


def test_affine_mean_flow_and_ivc_targets_and_gradients_with_chunk_mask():
    # A linear actor makes the material derivative w_x*(noise-data)+w_t analytic.
    agent = create(horizon_length=2).native
    class LinearNetwork:
        def select(self, name):
            assert name == 'actor_mean_flow'
            return lambda obs, x, times, params: params[0]*x + params[1]*times[:, :1] + params[2]*times[:, 1:]
    model = agent.replace(network=LinearNetwork())
    data = jnp.array([[.1, .4], [.2, -.3], [-.3, .4], [.5, .7]])
    valid = jnp.array([[1, 0], [1, 1], [1, 0], [1, 1]])
    batch = dict(actions=data[..., None], valid=valid, observations=jnp.zeros((4, 3)))
    rng, params = jax.random.PRNGKey(81), jnp.array([.4, -.3, .6])
    _, noise_key, time_key = jax.random.split(rng, 3)
    times = jax.nn.sigmoid(jax.random.normal(jax.random.split(time_key)[1], (4, 2))-.4)
    t, r = times.max(1, keepdims=True), times.min(1, keepdims=True)
    noise = jax.random.normal(noise_key, data.shape)
    v = noise - data
    x = data + t*v
    expected_gradient = np.zeros(3)
    expected_losses = []
    for endpoint in (r, t):
        target = v - (t-endpoint)*(params[0]*v + params[1])
        residual = params[0]*x + params[1]*t + params[2]*endpoint - target
        weight = valid/jnp.sqrt(residual**2 + 1e-3)
        expected_losses.append(jnp.mean(weight * residual**2))
        expected_gradient += [jnp.mean(2*weight*residual*f) for f in (x, t, endpoint)]
    (total, info), actual_gradient = jax.value_and_grad(
        lambda p: model.actor_loss(batch, p, rng), has_aux=True)(params)
    np.testing.assert_allclose([info['mean_flow_loss'], info['ivc_loss'], total],
                               [*expected_losses, sum(expected_losses)], rtol=1e-5)
    np.testing.assert_allclose(actual_gradient, expected_gradient, rtol=1e-5, atol=1e-6)


def test_candidate_selection_preserves_scalar_actions_and_singleton_batches():
    agent = create()
    for shape in ((3,), (1, 3), (4, 3)):
        obs = jnp.arange(np.prod(shape), dtype='f').reshape(shape)
        key = jax.random.PRNGKey(9)
        trace = agent.native.deployment_trace(obs, key)
        act = agent.sample_actions(obs, key)
        assert act.shape == (*shape[:-1], 1)
        index = np.argmax(trace['candidate_q'], axis=-1)
        best = np.take_along_axis(trace['candidate_actions'], index[..., None, None], axis=-2)
        np.testing.assert_allclose(act, best[..., 0, :], atol=1e-6)
        np.testing.assert_allclose(act, jnp.clip(trace['raw_actions'], -1, 1), atol=1e-6)
