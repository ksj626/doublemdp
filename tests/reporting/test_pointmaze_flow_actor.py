"""The actor plots use the training computation path, including its Jacobians."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from doublemdp.registry import agent_class
from doublemdp.visualization.pointmaze_flow_actor import probe_spec, sample_probe


def create(method, **kwargs):
    config = dict(actor_hidden_dims=(8,), value_hidden_dims=(8,), batch_size=4,
                  ensemble_ct=2, num_qs=2, h=1, flow_steps=4)
    config.update(kwargs)
    return agent_class(method).create(11, np.zeros((4, 2), 'f'), np.zeros((4, 2), 'f'), config)


def inputs():
    obs = jnp.asarray([[.3, -.6]], dtype=jnp.float32)
    key = jax.random.PRNGKey(2)
    replay = jnp.asarray([[[.75, -.1]]], dtype=jnp.float32)
    return obs, key, replay


def test_fbrac_bptt_matches_each_suffix_finite_difference_and_full_native_flow():
    agent = create('fbrac', alpha=2., best_of_n=8)
    obs, key, _ = inputs()
    r = sample_probe('fbrac', agent, obs, key[None,None], None)
    nodes = probe_spec('fbrac', agent)['step_indices']
    latents, velocities, values, gradients, latent_gradients = [
        np.asarray(r[k])[0, 0] for k in ('input_latents', 'actions', 'values', 'gradients', 'latent_gradients')
    ]
    native, cfg = agent.native, agent.config
    z = jax.random.normal(key, (2,))
    expected = native.compute_flow_actions(obs, z[None])[0]
    np.testing.assert_allclose(r['query_actions'][0, 0, 0], expected, atol=1e-6)
    # BPTT through the tail of the flow differs from dQ/d(clipped final action).
    for i, x, velocity, q, dv, dx in zip(nodes, latents, velocities, values, gradients, latent_gradients):
        def suffix(node, start):
            for j in range(start, cfg['flow_steps']):
                v = agent.network.select('actor_flow')(
                    obs[0], node, jnp.asarray([j / cfg['flow_steps']]), is_encoded=True)
                node = node + v / cfg['flow_steps']
            return agent.network.select('critic')(obs[0], jnp.clip(node, -1., 1.)).mean()
        def endpoint_from_velocity(output):
            return suffix(x + output / cfg['flow_steps'], i + 1)
        np.testing.assert_allclose(q, suffix(x, i), atol=1e-6)
        np.testing.assert_allclose(q, endpoint_from_velocity(velocity), atol=1e-6)
        eps = .001
        for score, point, reported in ((lambda z: suffix(z, i), x, dx),
                                       (endpoint_from_velocity, velocity, dv)):
            numeric = [(score(point + v * eps) - score(point - v * eps)) / (2 * eps * cfg['alpha'])
                       for v in np.eye(2)]
            np.testing.assert_allclose(reported, numeric, atol=3e-4, rtol=3e-3)


@pytest.mark.parametrize('method', ['fin','rql','adjointer','shourcut'])
def test_local_value_signal_uses_replay_anchor_online_actor_and_output_weight(method):
    agent = create(method, alpha=3.)
    obs, key, replay = inputs()
    r = sample_probe(method, agent, obs, key[None,None], replay)
    i, t, dt = 1, .5, .25
    x = (1-t)*jax.random.normal(key, (2,)) + t*replay[0,0]
    np.testing.assert_allclose(r['input_latents'][0,0,i], x)
    net, time = agent.network, jnp.asarray([t])
    if method in ('rql','adjointer'):
        v = net.select('actor')(jnp.concatenate((obs[0],x,time))).mode()
        def value(out):
            return net.select('value')(jnp.concatenate((obs[0],x+dt*out,time+dt))).mean()
        scale = 1.
    else:
        # Shourcut queries the same dyadic minimum span as small_step_loss.
        span = (jnp.asarray([dt]),) if method == 'shourcut' else ()
        v = net.select('actor_flow')(obs[0], x, time, *span)
        def value(out):
            return net.select('critic')(obs[0], x+dt*out, time+dt).mean()
        scale = agent.config['small_step_fraction'] if method=='shourcut' else 1/agent.config['alpha']
    np.testing.assert_allclose(r['values'][0,0,i], value(v), atol=1e-6)
    np.testing.assert_allclose(r['gradients'][0,0,i], scale*jax.grad(value)(v), atol=1e-6)


@pytest.mark.parametrize('method', ['fql','fac'])
def test_one_step_student_q_backpropagates_through_actor_loss_clip(method):
    agent = create(method, normalize_q_loss=True)
    obs, key, _ = inputs()
    net, z = agent.network, jax.random.normal(key,(2,))
    r = sample_probe(method, agent, obs, key[None,None], None)
    raw = net.select('actor_onestep' if method=='fac' else 'actor_onestep_flow')(obs[0],z)
    def score(u):
        return net.select('critic')(obs[0], jnp.clip(u,-1.,1.)).mean()
    np.testing.assert_allclose(r['actions'][0,0,0],raw,atol=1e-6)
    np.testing.assert_allclose(r['normalizer'][0,0], jnp.abs(score(raw)),atol=1e-6)
    np.testing.assert_allclose(r['gradients'][0,0,0],jax.grad(score)(raw),atol=1e-6)
