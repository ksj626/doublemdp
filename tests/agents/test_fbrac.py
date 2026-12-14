"""FBRAC's BPTT, clipping, scaled objective, and native chunk contract."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from doublemdp.agents.flow.fbrac.agent import FBRACAgent
from doublemdp.agents.flow.fbrac.native import FBRACAgent as NativeFBRAC
from tests.agents.test_flow_parity import native_pair, tree_close


def test_euler_gradient_includes_every_intermediate_action_and_final_clip():
    # v_theta(x,t)=theta*x has a closed-form Euler recurrence. Detaching any
    # intermediate latent, using an untrained teacher, or clipping each inner
    # step instead of the final action changes this derivative or endpoint.
    class Network:
        def select(self, name):
            assert name == 'actor_flow'
            return lambda obs, x, t, is_encoded, params: params['theta'] * x

    agent = SimpleNamespace(config={'flow_steps': 4}, network=Network())
    noise, obs = jnp.array([[.2]], dtype=jnp.float32), jnp.zeros((1, 2))

    def endpoint(theta, x=noise):
        return NativeFBRAC.compute_flow_actions.__wrapped__(agent, obs, x, {'theta': theta})

    theta = .7
    expected = .2 * (1 + theta / 4)**4
    derivative = .2 * (1 + theta / 4)**3
    np.testing.assert_allclose(endpoint(theta), expected, rtol=1e-6)
    np.testing.assert_allclose(jax.grad(lambda w: endpoint(w).sum())(theta), derivative, rtol=1e-6)
    np.testing.assert_array_equal(endpoint(theta, jnp.ones((1, 1)) * 4), [[1.]])
    # A large initial latent shrinks below the bound before final clipping;
    # clipping intermediate states would incorrectly shrink it much further.
    np.testing.assert_allclose(endpoint(-2., jnp.ones((1, 1)) * 8), [[.5]], rtol=1e-6)


@pytest.mark.parametrize('horizon', [1, 5])
def test_source_scaled_actor_objective_targets_and_chunk_deployment(horizon):
    agent, reference, batch = native_pair('fbrac', horizon)
    key = jax.random.PRNGKey(52)
    losses = []
    for alpha in (1., 3.):
        cfg = agent.native.config.copy({'alpha': alpha})
        native = agent.native.replace(config=cfg)
        loss, metrics = native.actor_loss(batch, native.network.params, key)
        losses.append((loss, metrics['bc_flow_loss']))
    # Multiplying the Q term by 1/alpha is the actual source scaling, while
    # flow matching remains unscaled. The same key fixes both draws.
    np.testing.assert_allclose(losses[0][1], losses[1][1], rtol=0, atol=0)
    np.testing.assert_allclose(losses[0][0]-losses[0][1],
                               3*(losses[1][0]-losses[1][1]), rtol=2e-5, atol=1e-6)
    critic_grad = jax.grad(lambda p: agent.native.critic_loss(batch, p, key)[0])(agent.network.params)
    for name in ('modules_actor_flow', 'modules_target_critic'):
        assert all(np.all(np.asarray(x) == 0) for x in jax.tree_util.tree_leaves(critic_grad[name]))
    actual = agent.sample_actions(batch['observations'], key)
    expected = reference.sample_actions(batch['observations'], rng=key)
    tree_close(actual.reshape(expected.shape), expected)
    assert actual.shape == ((6, horizon, 2) if horizon > 1 else (6, 2))
    assert set(agent.network.params) == {'modules_actor_flow', 'modules_critic', 'modules_target_critic'}
    cost = agent.inference_cost()
    assert cost['candidate_count'] == 2
    assert cost['nfe'] == 2 * agent.config['flow_steps']
    assert cost['critic_evaluations'] == 2 and cost['critic_ensemble_size'] == 3
    assert cost['action_chunk_length'] == horizon


@pytest.mark.parametrize('field,value', [('alpha', 0), ('alpha', -1), ('alpha', float('nan')),
                                       ('flow_steps', 0), ('best_of_n', 0),
                                       ('num_qs', 0), ('num_qs', 1), ('horizon_length', 0)])
def test_undefined_loss_and_sampler_settings_fail_before_initialization(field, value):
    with pytest.raises(ValueError, match=field):
        FBRACAgent.create(1, np.zeros((2, 3)), np.zeros((2, 2)), {field: value})
