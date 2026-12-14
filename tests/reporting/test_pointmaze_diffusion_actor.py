import numpy as np
import pytest

from doublemdp.visualization.pointmaze_diffusion_actor import probe_spec, sample_probe


def examples():
    rng = np.random.default_rng(10)
    states = rng.normal(size=(3, 2)).astype('f')
    keys = rng.integers(0, 2**32, size=(3, 2, 2), dtype='uint32')
    anchors = rng.normal(size=(3, 2, 4)).astype('f')
    return states, keys, anchors


@pytest.mark.parametrize('guidance,sampler', [('soft', 'ddim'), ('hard', 'ddpm'), ('denoised', 'ddpm'), ('denoised', 'ddim')])
def test_dac_probe_matches_native_value_gradient(guidance, sampler):
    jax = pytest.importorskip('jax')
    import jax.numpy as jnp
    from doublemdp.agents.diffusion.dac.agent import DACAgent

    states, keys, anchors = examples()
    cfg = dict(hidden_dims=[16, 16], num_qs=2, time_dim=8, T=6, ddim_step=3, sampler=sampler, Q_guidance=guidance)
    base = DACAgent.create(12, states, anchors[:, 0], cfg)
    probe = sample_probe('dac', base, states, keys, anchors)
    n = base.native
    obs, anchor = states[0], anchors[0, 0]
    key, noise_key = jax.random.split(keys[0, 0])
    noise = jax.random.normal(noise_key, anchor.shape)
    normalizer = jnp.abs(n.policy_critic(obs, anchor)).mean() + 1e-6
    np.testing.assert_allclose(probe['normalizer'][0, 0], normalizer, atol=2e-6)
    if guidance == 'denoised':
        def score(prior):
            a, _ = n.action_decoder(key, n.actor.apply, n.actor.params, obs[None], prior[None], 1., True)
            return n.policy_critic(obs, a[0]).mean(), a[0]
        (value, endpoint), grad = jax.value_and_grad(score, has_aux=True)(noise)
        np.testing.assert_allclose(probe['actions'][0, 0, -1], endpoint, atol=1e-5)
        np.testing.assert_allclose(probe['values'][0, 0], value, atol=1e-5)
    else:
        sigma = jnp.sqrt(1-n.alpha_hats[n.T])
        action = jnp.sqrt(n.alpha_hats[n.T])*anchor + sigma*noise
        np.testing.assert_allclose(probe['query_actions'][0, 0, 0], action, atol=2e-6)
        grad = jax.grad(lambda a: n.policy_critic(obs, a).mean())(action)
        weight = sigma if guidance == 'soft' else 1.
        # Compare the signal on the actual noise prediction to its signed loss term.
        grad = -jax.grad(lambda eps: jnp.mean(weight * grad * eps))(probe['actions'][0, 0, 0])
    np.testing.assert_allclose(probe['gradients'][0, 0, 0], grad, rtol=3e-4, atol=1e-5)


def test_bdpo_is_phase_gated_and_uses_endpoint_q():
    jax = pytest.importorskip('jax')
    from doublemdp.agents.diffusion.bdpo.agent import BDPOAgent, default_config
    states, keys, anchors = examples()
    cfg = default_config('smoke')
    cfg['critic']['q_target'] = 'mean'
    base = BDPOAgent.create(12, states, anchors[:, 0], cfg)
    assert probe_spec('bdpo', base) is None
    base.prepare_training()
    probe = sample_probe('bdpo', base, states, keys, anchors)
    # The last step adds no posterior noise, so all N successors are identical.
    endpoint = probe['actions'][0, 0, -1]
    q, grad = jax.value_and_grad(lambda a: base.policy_q0(states[:1], a[None]).mean())(endpoint)
    np.testing.assert_allclose(probe['values'][0, 0, -1], q, atol=2e-6)
    np.testing.assert_allclose(probe['gradients'][0, 0, -1], grad, atol=2e-6)


def test_rebrac_minimum_online_q_at_actor_output():
    jax = pytest.importorskip('jax')
    from doublemdp.agents.simple.rebrac.agent import ReBRACAgent
    states, keys, anchors = examples()
    base = ReBRACAgent.create(12, states, anchors[:, 0], dict(hidden_dim=16))
    probe = sample_probe('rebrac', base, states, keys, None)
    a = base.sample_actions(states)[0]
    q, grad = jax.value_and_grad(lambda x: base.critic.apply_fn(base.critic.params, states[:1], x[None]).min())(a)
    np.testing.assert_allclose(probe['values'][0, :, 0], q, atol=2e-6)
    np.testing.assert_allclose(probe['gradients'][0, 0, 0], grad, atol=2e-6)


@pytest.mark.parametrize('mode', ['native', 'crossq'])
def test_diffusion_ql_replays_full_path_derivative_without_rng_mutation(mode):
    torch = pytest.importorskip('torch')
    from doublemdp.agents.diffusion.diffusion_ql.agent import DiffusionQLAgent
    states, keys, anchors = examples()
    base = DiffusionQLAgent.create(12, states, anchors[:, 0], dict(n_timesteps=3, target_learning=dict(mode=mode)))
    buffers = {name: v.clone() for name, v in base.native.critic.named_buffers()}
    if mode == 'crossq':
        assert buffers and not base.native.critic.training
    before = torch.get_rng_state().clone()
    probe = sample_probe('diffusion_ql', base, states, keys, None)
    partial = sample_probe('diffusion_ql', base, states[1:], keys[1:], None)
    for name in probe:
        np.testing.assert_allclose(probe[name][1:], partial[name], rtol=3e-4, atol=1e-5)
    assert torch.equal(before, torch.get_rng_state())
    for name, v in base.native.critic.named_buffers():
        assert torch.equal(v, buffers[name])
    assert all(p.grad is None for p in base.native.critic.parameters())

    # Independent numerical perturbation of x_T, holding the posterior tape fixed.
    n = base.native
    tape = torch.tensor(np.random.default_rng(keys[0, 0]).standard_normal((4, 4), dtype=np.float32))
    direction = torch.tensor([1., -.5, .2, -.3])
    def score(offset):
        x = (tape[0] + offset*direction)[None]
        obs = torch.tensor(states[:1])
        for i, t in enumerate(range(2, -1, -1)):
            mean, _, logvar = n.actor.p_mean_variance(x, torch.tensor([t]), obs)
            x = mean + (t > 0)*(.5*logvar).exp()*tape[i+1]
        q = n.critic(obs, x.clamp(-1, 1))[int(np.random.default_rng(0).integers(2))]
        return q.detach().item()*n.eta
    numerical = (score(.001)-score(-.001))/.002
    projected = probe['gradients'][0, 0, 0] @ direction.numpy()
    np.testing.assert_allclose(projected, numerical, atol=1e-4, rtol=.01)
