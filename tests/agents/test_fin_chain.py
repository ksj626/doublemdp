"""FIN reverse trajectories and bootstrap prefixes, boundaries, and gradients."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from doublemdp.agents.flow.adjointer.sde import sde_prefix
from doublemdp.agents.flow.fin.chain import flow_prefix, reverse_flow


@pytest.mark.parametrize('steps', [1, 5])
def test_reverse_flow_matches_closed_form_linear_field_and_detaches(steps):
    actions = jnp.array([[.8, -.9], [.2, -.3], [.7, .1], [-.4, .6]])
    times = jnp.array([[0.], [.5], [.237], [1.]])
    scale = -.8
    velocity = lambda x, t: scale*x
    actual = jax.jit(lambda a: reverse_flow(velocity, a, times, steps))(actions)
    expected = actions*(1-scale*(1-times)/steps)**steps
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)
    np.testing.assert_array_equal(actual[-1], actions[-1])
    assert float(actual[0, 0]) > 1  # Reverse trajectories must remain unclipped.
    parameter_grad = jax.grad(lambda w: reverse_flow(
        lambda x, t: w*x, actions, times, steps).sum())(scale)
    action_grad = jax.grad(lambda a: reverse_flow(velocity, a, times, steps).sum())(actions)
    assert float(parameter_grad) == 0
    np.testing.assert_array_equal(action_grad, jnp.zeros_like(actions))


def test_reverse_flow_evaluates_time_from_one_to_each_requested_stop():
    actions = jnp.array([[.3, -.4], [-.7, .2], [.1, .9]])
    times = jnp.array([[0.], [.35], [1.]])
    steps = 4
    # Summing a time-affine velocity over reverse Euler evaluations has this
    # closed form; it detects a forward clock or a fixed 1/F reverse step.
    offset = jnp.array([[.2, -.3]])
    slope = jnp.array([[.5, .7]])
    actual = reverse_flow(lambda x, t: offset+slope*t, actions, times, steps)
    duration = 1-times
    expected = actions-offset*duration-slope*(duration-duration**2*(steps-1)/(2*steps))
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)


@pytest.mark.parametrize('chain', ['ode', 'sde'])
def test_prefixes_match_independent_steps_and_qam_endpoint(chain):
    steps = 4
    dt = 1 / steps
    initial = jnp.array([[.2, -.8], [1.8, .1], [-.3, .7], [2.1, -.1]])
    stops = jnp.array([0, 1, 3, steps])
    key = jax.random.PRNGKey(401)
    velocity = lambda x, t: .3 * x + .2 * t
    actual = flow_prefix(velocity, initial, stops, key, steps, chain)
    x = initial
    expected = [initial]
    for i in range(steps):
        t = jnp.full_like(x[:, :1], i * dt)
        v = velocity(x, t)
        if chain == 'ode' or i == steps - 1:
            x = x + dt * v
        else:
            sigma = jnp.sqrt(2 * (1 - t + dt) / (t + dt))
            z = jax.random.normal(jax.random.fold_in(key, i), x.shape)
            x = x + dt * (2 * v - x / (t + dt)) + jnp.sqrt(dt) * sigma * z
        expected.append(x)
    expected = jnp.stack(expected)[stops, jnp.arange(len(stops))]
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)
    np.testing.assert_array_equal(actual[0], initial[0])
    if chain == 'ode':
        assert float(actual[-1, 0]) > 1  # No intermediate/endpoint clipping.
    gradient = jax.grad(lambda scale: flow_prefix(
        lambda x, t: scale*x, initial, stops, key, steps, chain).sum())(.3)
    assert float(gradient) == 0


def test_sde_prefix_matches_adjointer_and_reuses_absolute_step_keys():
    steps = 5
    key = jax.random.PRNGKey(53)
    initial = jax.random.normal(jax.random.PRNGKey(11), (3, 4, 2))
    stops = jnp.array([0, 2, 4])
    velocity = lambda x, t: .1*x - t
    actual = jax.jit(lambda x: flow_prefix(velocity, x, stops, key, steps))(initial)
    expected = sde_prefix(velocity, initial, jnp.broadcast_to(stops[:, None, None], (3, 4, 1)), key, steps)
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)
    # Keeping the random draw shape fixed, extending another row's horizon
    # cannot change a finished row's Brownian tape or result.
    longer = flow_prefix(velocity, initial, jnp.array([5, 2, 4]), key, steps)
    np.testing.assert_array_equal(actual[1:], longer[1:])


def test_one_step_sde_endpoint_is_ode_and_stop_zero_is_noise():
    initial = jnp.array([[2., -.2], [-.4, .8]])
    velocity = lambda x, t: jnp.ones_like(x) * .3
    actual = flow_prefix(velocity, initial, jnp.array([0, 1]), jax.random.PRNGKey(0), 1)
    np.testing.assert_array_equal(actual[0], initial[0])
    np.testing.assert_allclose(actual[1], initial[1]+.3)
