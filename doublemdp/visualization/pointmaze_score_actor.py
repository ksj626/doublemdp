"""Action-space critic signals used in Q-Flow, QAM, and QSM actor regression.

The arrows give the component of negative loss gradient on the actor output
attributable to critic guidance, before the mean over rows. Also save the
corresponding additive correction to each regression target.
"""
from functools import lru_cache


METHODS = ('qflow', 'qflow_advanced', 'qam', 'qsm_offline_port')


def _qam_indices(steps):
    return sorted({0, steps // 2, steps - 1})


def _ddpm_indices(steps):
    return sorted({steps, max(1, steps // 2), 1}, reverse=True)


def probe_spec(method, base):
    cfg = base.config
    if method in ('qflow', 'qflow_advanced'):
        return dict(
            times=[0., .5, 1.], panels=['Noise, t=0', 'Interpolation, t=0.5', 'Replay, t=1'],
            value='Mean online time-conditioned critic Q(s,x_t,t) at x_t=(1-t)z+t*a_replay.',
            gradient='Value-induced ascent on predicted velocity: (2/D) grad_x mean(tc_critic)/(guidance_lambda+1e-8).',
            actions='Predicted velocity', coordinate='velocity output', replay=True,
            target_corrections='Additive critic guidance in the flow-matching target; D is the flat action dimension.',
            boundary_convention='The two endpoints show boundary slices of the continuous actor objective; training samples t in [0,1).')
    if method == 'qsm_offline_port' and cfg['inv_temp'] != 0:
        steps = cfg['diffusion_steps']
        indices = _ddpm_indices(steps)
        critic = 'target_critic' if cfg['use_target_critic_grad'] else 'critic'
        return dict(
            times=[1-i/steps for i in indices], panels=[f'DDPM step {i}/{steps}' for i in indices],
            value=f'Mean {critic} on sqrt(alpha_hat[t])*a_replay + sqrt(1-alpha_hat[t])*z.',
            gradient='Value-induced ascent on predicted noise: -(2/D) inv_temp grad_x mean(Q).',
            actions='Predicted noise', coordinate='predicted noise', replay=True, critic_lookup=critic,
            target_corrections='Signed critic contribution -inv_temp grad_x mean(Q); D is the flat action dimension.',
            diffusion_indices=indices, time_convention='k=1-t/T; t ranges from 1 to T in the actor loss.',
            reduction='Per-valid-row, before averaging over the batch. Alpha weights the separate noise-BC term.')
    if method == 'qam' and cfg['inv_temp'] != 0:
        steps = cfg['flow_steps']
        indices = _qam_indices(steps)
        critic = 'target_critic' if cfg['use_target_grad'] else 'critic'
        return dict(
            times=[i/steps for i in indices], panels=[f'Adjoint at t={i}/{steps}' for i in indices],
            value=f'Mean endpoint {critic} on the sampled training SDE path; the same endpoint value colors each slice.',
            gradient='Value-induced ascent on predicted fast velocity: -4 adj_i, using the native backward slow-drift adjoint.',
            actions='Predicted fast velocity', coordinate='fast velocity output', replay=False, critic_lookup=critic,
            target_corrections='Additive fast-velocity target correction -(sigma_i**2/2)*adj_i.',
            endpoint_clip=bool(cfg['clip_adj']), residual=bool(cfg['residual']),
            time_convention='Training SDE nodes from 0 through (F-1)/F. The endpoint seeds the adjoint.',
            terminal_adjoint='-inv_temp * grad_raw_endpoint mean(Q); includes the clip Jacobian if clip_adj is enabled.')
    return None


@lru_cache(maxsize=4)
def _sampler(method, training_batch_size):
    import jax
    import jax.numpy as jnp

    if method == 'qam':
        def one(native, obs, key):
            cfg = native.config
            steps = cfg['flow_steps']
            indices = jnp.asarray(_qam_indices(steps))
            # The native routine supplies exactly the stochastic training
            # trajectory and backward slow-field VJPs used by the actor.
            xs, adjs, times, _ = native.adj_matching(obs[None], key)
            h = 1. / steps
            slow = native.network.select('target_actor_slow' if cfg['target_actor'] else 'actor_slow')
            endpoint = xs[-1] + h * slow(obs[None], xs[-1], times[-1])
            critic = native.network.select('target_critic' if cfg['use_target_grad'] else 'critic')
            action = jnp.clip(endpoint, -1., 1.) if cfg['clip_adj'] else endpoint
            scores = critic(obs[None], action)
            sigma_squared = 2 * (1 - times[indices, 0] + h) / (times[indices, 0] + h)
            adjoint = adjs[indices, 0]
            # The native one-head critic squeezes the ensemble axis. In that
            # case adj_matching's mean(axis=0) averages over the training batch.
            if scores.ndim == 1:
                adjoint /= training_batch_size
            noisy = xs[indices, 0]
            states = jnp.broadcast_to(obs, (len(indices), obs.shape[-1]))
            velocity = native.network.select('actor_fast')(states, noisy, times[indices, 0])
            # Native loss sums (2*v/sigma + sigma*adj)^2 across action
            # coordinates and time. Its critic-dependent ascent is -4*adj.
            return dict(actions=velocity, values=jnp.broadcast_to(scores.mean(), indices.shape),
                        gradients=-4 * adjoint, target_corrections=-0.5 * sigma_squared * adjoint,
                        input_latents=noisy, query_actions=jnp.broadcast_to(action[0], noisy.shape))

        return jax.jit(jax.vmap(jax.vmap(one, in_axes=(None, None, 0)), in_axes=(None, 0, 0)))

    def one(native, obs, key, action):
        z = jax.random.normal(key, action.shape)
        if method == 'qsm_offline_port':
            indices = jnp.asarray(_ddpm_indices(native.config['diffusion_steps']))
            alpha = native.alpha_hats[indices, None]
            noisy = jnp.sqrt(alpha)*action + jnp.sqrt(1-alpha)*z
            name = 'target_critic' if native.config['use_target_critic_grad'] else 'critic'
            q = native.network.select(name)
            scale = -native.config['inv_temp']
            features = ()
            times = indices[:, None]
        else:
            times = jnp.asarray([0., .5, 1.], action.dtype)[:, None]
            noisy = (1-times)*z + times*action
            q = native.network.select('tc_critic')
            scale = 1. / (native.config['guidance_lambda'] + 1e-8)
            features = (native._get_time_features(times),)
        states = jnp.broadcast_to(obs, (len(noisy), obs.shape[-1]))

        def query(x):
            scores = q(states, x, *features)
            if scores.ndim == 1:
                return scores.sum() / training_batch_size, scores
            values = scores.mean(axis=0)
            return values.sum(), values
        (_, values), grads = jax.value_and_grad(query, has_aux=True)(noisy)
        if method == 'qsm_offline_port':
            prediction = native.network.select('actor')(states, noisy, times)
        else:
            prediction = native.network.select('actor_bc_flow')(states, noisy, times, is_encoded=True)
        target_correction = scale * grads
        # Negative gradient of mean((prediction - target)**2) due solely to
        # the critic correction, excluding the velocity/noise regression term.
        return dict(actions=prediction, values=values, gradients=(2 / action.size) * target_correction,
                    target_corrections=target_correction, input_latents=noisy, query_actions=noisy)

    return jax.jit(jax.vmap(jax.vmap(one, in_axes=(None, None, 0, 0)), in_axes=(None, 0, 0, 0)))


def sample_probe(method, base, observations, keys, replay_actions, *, training_batch_size=None):
    """Sample state × draw × training slice (× joint action coordinate)."""
    args = (base.native, observations, keys)
    if method != 'qam':
        if replay_actions is None:
            raise ValueError(f'{method} actor probe requires replay actions')
        args += (replay_actions,)
    return _sampler(method, training_batch_size or base.config['batch_size'])(*args)
