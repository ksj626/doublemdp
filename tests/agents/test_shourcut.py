"""Numerical checks for the custom inner-value shortcut and its EMA teacher."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from doublemdp.agents.flow.shourcut.agent import ShourcutAgent
from doublemdp.agents.flow.shourcut.native import ShourcutAgent as Native, sample_interval
from doublemdp.experiments.planning import resolved_configuration
from tests.agents.test_flow_parity import tree_close


def test_position_penalty_local_gradient_and_detached_composition():
    delta = 1 / 8
    alpha = 2.4
    x = jnp.array([[0.2, -0.4], [0.1, 0.6], [0.3, 0.8]])
    t = jnp.array([[0.125], [0.5], [0.]])
    h = jnp.array([[0.25], [0.5], [1.]])
    direction = -x + .4
    valid = jnp.array([1., 0., 1.])
    obs = jnp.array([[1.], [0.], [0.5]])
    def endpoint(weight, x, t, h):
        return x + h * weight * (x + t + h)
    def critic(o, y, time):
        return jnp.stack([y.sum(-1), 3*y.sum(-1) + time[:, 0]])
    def objectives(student, teacher):
        harness = SimpleNamespace(config=dict(flow_steps=8, alpha=alpha),
            network=SimpleNamespace(select=lambda name: critic),
            shortcut=lambda o, a, t, h, *, target=False, params=None:
                endpoint(teacher if target else params, a, t, h))
        small, _ = Native.small_step_loss(harness, obs, x, t, direction, valid, student)
        large, _ = Native.shortcut_loss(harness, obs, x, t, h, valid, student)
        return jnp.stack([small, large])
    def expected(student, teacher):
        y = endpoint(student, x, t, delta)
        local = alpha/delta * ((y-(x+delta*direction))**2).mean(-1) - critic(obs, y, t+delta).mean(0)
        mid = endpoint(teacher, x, t, h/2)
        final = endpoint(teacher, mid, t+h/2, h/2)
        consistency = ((endpoint(student, x, t, h) - jax.lax.stop_gradient(final))**2).mean(-1)
        return jnp.stack([(local*valid).mean(), (consistency*valid).mean()])
    actual = objectives(.4, .7)
    np.testing.assert_allclose(actual, expected(.4, .7), rtol=2e-6)
    for arg in (0, 1):
        np.testing.assert_allclose(jax.jacrev(objectives, arg)(.4, .7),
                                   jax.jacrev(expected, arg)(.4, .7), atol=2e-6)


def test_interval_grid_and_whole_span():
    for minimum, widths in ((True, {.125}), (False, {.25,.5,1.})):
        t, h = map(np.asarray, sample_interval(jax.random.PRNGKey(5), 512, 8, minimum=minimum))
        assert set(h.ravel()) == widths
        assert np.all(t >= 0) and np.all(t+h <= 1)
        np.testing.assert_array_equal(t / h, np.floor(t / h))


@pytest.mark.parametrize('mode', ['native', 'online'])
def test_one_call_chunk_decision_post_update_teacher_and_resume(mode):
    rng = np.random.default_rng(19)
    obs = rng.normal(size=(6, 3)).astype('f')
    actions = rng.normal(size=(6, 3, 2)).astype('f')
    config = dict(action_chunking=True, horizon_length=3, flow_steps=4,
        actor_hidden_dims=(8,), value_hidden_dims=(8,), actor_ema=.8,
        target_learning=dict(mode=mode), alpha=1.5)
    agent = ShourcutAgent.create(4, obs, actions[:, 0], config)
    batch = dict(observations=obs, actions=actions,
        next_observations=rng.normal(size=(6, 3, 3)).astype('f'), valid=np.ones((6, 3)),
        rewards=rng.normal(size=(6, 3)).astype('f'), masks=np.ones((6, 3)))
    before = agent.network.params['modules_target_actor_flow']
    agent, info = agent.update(batch)
    assert all(np.isfinite(value) for value in info.values())
    params = agent.network.params
    tree_close(params['modules_target_actor_flow'], jax.tree.map(
        lambda old, new: .8*old+.2*new, before, params['modules_actor_flow']))
    key = jax.random.PRNGKey(12)
    noise = jax.random.normal(key, (6, 6))
    zeros = jnp.zeros((6, 1))
    v = agent.network.select('actor_flow')(obs, noise, zeros, jnp.ones_like(zeros))
    expected = jnp.clip(noise+v, -1, 1).reshape(6, 3, 2)
    np.testing.assert_allclose(agent.sample_actions(obs, key), expected, atol=1e-6)
    assert agent.inference_cost()['actor_calls'] == 1
    restored = ShourcutAgent.from_state_dict(agent.state_dict())
    next_agent, logs = agent.update(batch)
    next_restored, other = restored.update(batch)
    tree_close(logs, other, 0, 0)
    tree_close(next_agent.network.params, next_restored.network.params, 0, 0)


def test_selected_task_weights_and_explicit_override():
    rows = [('ogbench:scene-play-singletask-task1-v0', 24),
            ('ogbench:antmaze-large-navigate-singletask-task1-v0', .8),
            ('ogbench:pointmaze-medium-navigate-singletask-task1-v0', 8)]
    for task, alpha in rows:
        config = resolved_configuration('shourcut', task, profile='native_reproduction')['config']
        assert config['agent']['alpha'] == pytest.approx(alpha)
        assert config['agent']['flow_steps'] == 8 and config['agent']['num_qs'] == 2
        assert config['profile'] == 'established_or_new_port'
    explicit = resolved_configuration('shourcut', rows[0][0], settings=[('agent.alpha', 3), ('agent.flow_steps', 4)])
    assert explicit['config']['agent']['alpha'] == 3
