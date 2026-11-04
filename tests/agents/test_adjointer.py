"""SDE stopping, bootstrap isolation, and complete continuation of Adjointer."""
import copy

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from doublemdp.agents.flow.adjointer.agent import AdjointerAgent, get_config
from doublemdp.agents.flow.adjointer.sde import sde_prefix
from doublemdp.agents.flow.rql.agent import RQLAgent
from tests.agents.test_rql import small_config, batch_for, tree_close, max_abs


def test_sde_prefix_matches_qam_equations_and_stops_each_row():
    f = 7
    stops = np.array([0, 1, 2, 4, 6])
    x0 = jnp.arange(10, dtype=jnp.float32).reshape(5, 2) - 4
    key = jax.random.PRNGKey(21)
    velocity = lambda x, t: .13 * x + .7 * t - .2
    actual = sde_prefix(velocity, x0, stops, key, f)
    # Independent scalar-row Euler-Maruyama reference using QAM's shifted
    # coefficients. This catches rounding the stop, freezing at the wrong
    # index, wrong time coordinates, ODE-only updates, and latent clipping.
    expected = np.array(x0)
    dt = 1 / f
    for i in range(f - 1):
        t = i / f
        z = np.asarray(jax.random.normal(jax.random.fold_in(key, i), x0.shape))
        for row, stop in enumerate(stops):
            if i < stop:
                x = expected[row].copy()
                drift = 2 * (.13 * x + .7 * t - .2) - x / (t + dt)
                expected[row] = x + dt * drift + np.sqrt(2 * dt * (1 - t + dt) / (t + dt)) * z[row]
    np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-6)
    np.testing.assert_array_equal(actual[0], x0[0])
    assert np.max(np.abs(actual)) > 1  # Latents are not clipped to actions.
    grad = jax.grad(lambda scale: sde_prefix(lambda x, t: scale * x, x0, stops, key, f).sum())(1.)
    assert float(grad) == 0


def test_bootstrap_uses_uniform_grid_next_observation_and_only_ema_actor():
    cfg = small_config(1)
    cfg.update(batch_size=4096, flow_steps=5)
    observations = jnp.ones((4096, 3))
    agent = AdjointerAgent.create(2, observations[:1], jnp.zeros((1, 2)), cfg)
    key = jax.random.PRNGKey(14)
    state = agent.bootstrap_state(observations, key)
    k = np.rint(np.asarray(state[:, -1]) * 5).astype(int)
    assert set(k) == set(range(5))
    counts = np.bincount(k, minlength=5)
    assert np.all(np.abs(counts - 4096 / 5) < 100)
    np.testing.assert_array_equal(state[:, :3], observations)
    noise = np.asarray(jax.random.normal(key, (4096, 2)))
    np.testing.assert_array_equal(state[k == 0, 3:-1], noise[k == 0])
    assert not np.allclose(state[k > 0, 3:-1], noise[k > 0])
    params = copy.deepcopy(agent.network.params)
    params['modules_actor'] = jax.tree_util.tree_map(lambda x: x + 10, params['modules_actor'])
    online_changed = agent.replace(network=agent.network.replace(params=params))
    np.testing.assert_array_equal(state, online_changed.bootstrap_state(observations, key))
    params = copy.deepcopy(agent.network.params)
    params['modules_target_actor'] = jax.tree_util.tree_map(jnp.zeros_like, params['modules_target_actor'])
    target_changed = agent.replace(network=agent.network.replace(params=params))
    assert not np.allclose(state[k > 0, 3:-1], target_changed.bootstrap_state(observations, key)[k > 0, 3:-1])


@pytest.mark.parametrize('h', [1, 5])
def test_only_critic_target_changes_and_restore_preserves_next_update(h):
    cfg = small_config(h)
    batch = batch_for(cfg)
    args = (9, batch['observations'][0], batch['actions'][0], cfg)
    rql, agent = RQLAgent.create(*args), AdjointerAgent.create(*args)
    tree_close(agent.network.params, rql.network.params, 0, 0)
    key = jax.random.PRNGKey(43)
    _, actual = agent.total_loss(batch, agent.network.params, key)
    _, baseline = rql.total_loss(batch, rql.network.params, key)
    for metric in ('actor_loss', 'bc_loss', 'q', 'q_mean', 'q_pe_mean'):
        tree_close(actual[metric], baseline[metric], 0, 0)
    assert not np.isclose(actual['critic_loss'], baseline['critic_loss'])
    tree_close(agent.sample_actions(batch['observations'][0, 0], key),
               rql.sample_actions(batch['observations'][0, 0], key), 0, 0)
    grad = jax.grad(lambda p: agent.total_loss(batch, p, key)[1]['critic_loss'])(agent.network.params)
    assert max_abs(grad['modules_value']) > 0
    for name in ('actor', 'target_actor', 'target_value'):
        assert max_abs(grad['modules_' + name]) == 0
    agent, info = agent.update(batch)
    assert all(np.all(np.isfinite(x)) for x in info.values())
    restored = AdjointerAgent.create(*args).restore_bytes(agent.to_bytes())
    assert isinstance(restored, AdjointerAgent)
    agent, info = agent.update(batch)
    restored, resumed_info = restored.update(batch)
    tree_close(agent.state_dict(), restored.state_dict(), 0, 0)
    tree_close(info, resumed_info, 0, 0)


def test_terminal_backup_and_one_step_flow_reduce_exactly_to_rql():
    cfg = small_config(1)
    batch = batch_for(cfg)
    batch['masks'][:] = 0
    key = jax.random.PRNGKey(2)
    for flow_steps in (1, 4):
        cfg['flow_steps'] = flow_steps
        args = (3, batch['observations'][0], batch['actions'][0], cfg)
        agent, rql = AdjointerAgent.create(*args), RQLAgent.create(*args)
        tree_close(agent.total_loss(batch, agent.network.params, key),
                   rql.total_loss(batch, rql.network.params, key), 0, 0)
        if flow_steps == 1:
            # The only sampled index is k=0, even on nonterminal transitions.
            nonterminal = {**batch, 'masks': np.ones_like(batch['masks'])}
            tree_close(agent.total_loss(nonterminal, agent.network.params, key),
                       rql.total_loss(nonterminal, rql.network.params, key), 0, 0)


def test_defaults_are_rql_defaults_except_name():
    from doublemdp.agents.flow.rql.agent import get_config as rql_config
    assert get_config().to_dict() == {**rql_config().to_dict(), 'agent_name': 'adjointer'}
