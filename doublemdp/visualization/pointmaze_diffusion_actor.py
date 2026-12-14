"""PointMaze diagnostics for the value term of deterministic and diffusion actors."""
from functools import lru_cache

import numpy as np


METHODS = ('rebrac', 'diffusion_ql', 'dac', 'bdpo')

def _positions(last):
    """Nearest actual initial, middle and final nodes, with ties toward the endpoint."""
    return tuple(sorted({0, (last + 1) // 2, last}))


def _dac_steps(native):
    if native.sampler == 'ddim':
        return len(range(native.T, 0, -(native.T // native.ddim_step))) + native.num_last_repeats
    return native.T + native.num_last_repeats


def probe_spec(method, base):
    """Describe the actor's value signal for the current checkpoint and settings."""
    if method == 'rebrac':
        return dict(times=[1.], panels=['Generated action'], replay=False, coordinate='generated action',
                    value='Online minimum Q at the deterministic actor output.',
                    gradient='Action gradient of the minimum Q, with the configured detached Q normalization.')
    if method == 'diffusion_ql' and base.native.eta != 0:
        steps = base.native.actor.n_timesteps
        nodes = _positions(steps)
        return dict(times=[i / steps for i in nodes], panels=[f'DDPM node {i}/{steps}' for i in nodes],
                    replay=False, coordinate='DDPM path action', value='Selected online Q head at the generated action, shared across path nodes.',
                    gradient='BPTT through remaining DDPM steps and clipping, scaled by eta and the detached mean absolute other-head Q. One seeded head choice per diagnostic batch.',
                    endpoint='Direct derivative at the final clamped action. Earlier nodes include clipping of predicted clean actions and the final action clamp.')
    if method == 'dac':
        native = base.native
        if native.Q_guidance == 'denoised':
            steps = _dac_steps(native)
            nodes = _positions(steps)
            return dict(times=[i / steps for i in nodes], panels=[f'{native.sampler.upper()} node {i}/{steps}' for i in nodes],
                        replay=True, coordinate='decoder path action', value='Mean policy-critic Q at the generated endpoint, shared across path nodes.',
                        gradient='BPTT through the remaining train-actor decoder, divided by mean absolute replay Q plus 1e-6.',
                        endpoint=('Direct derivative at the decoder output. Earlier nodes include '
                                  + ('clipping of clean predictions.' if native.sampler == 'ddpm' else 'clipping of updated latent states.')))
        if not native.use_guidance_loss:
            return None
        indices = _positions(native.T - 1)
        return dict(times=[i / native.T for i in indices], panels=[f'Replay noise t={native.T-i}/{native.T}' for i in indices],
                    replay=True, coordinate='predicted noise', actions='Predicted noise', value='Mean policy-critic Q at a forward-noised replay action.',
                    gradient=f'{native.Q_guidance.capitalize()} value-induced ascent on predicted noise: negative Q gradient including native schedule, action-dimension and detached replay Q scaling.')
    if method == 'bdpo' and not base._is_pretraining and base._n_training_steps >= base.warmup_steps:
        steps = base.actor.steps
        nodes = [i+1 for i in _positions(steps-1)]
        return dict(times=[i / steps for i in nodes], panels=[f'Post-step t={steps-i}/{steps}' for i in nodes],
                    replay=True, coordinate='one-step denoised action', value='One-step successor V (Q0 at the endpoint), reduced over denoising trials and critic heads using the actor objective.',
                    gradient='Derivative with respect to a common action displacement of the sampled one-step outputs. Stored actions average these outputs. Excludes the separate behavior penalty.')
    return None


@lru_cache(maxsize=32)
def _jax_kernel(method, settings):
    import jax
    import jax.numpy as jnp

    if method == 'rebrac':
        @jax.jit
        def run(actor, critic, states):
            actions = actor.apply_fn(actor.params, states)

            def value(a):
                heads = critic.predict(states, a) if hasattr(critic, 'predict') else critic.apply_fn(critic.params, states, a)
                q = heads.min(0)
                return q.sum(), q

            (_, q), gradients = jax.value_and_grad(value, has_aux=True)(actions)
            return actions, q, gradients
        return run

    if method == 'dac':
        guidance, sampler, steps, ddim_steps, repeats = settings
        if guidance == 'denoised':
            from doublemdp.agents.diffusion.dac.core.trace import ddpm_trace, ddim_trace
            length = (len(range(steps, 0, -(steps // ddim_steps))) if sampler == 'ddim' else steps) + repeats
            nodes = jnp.array(_positions(length))

        def one(actor, critic, alphas, hats, obs, key, anchor):
            normalizer = jnp.abs(critic(obs, anchor)).mean() + 1e-6
            key, eps_key = jax.random.split(key)
            noise = jax.random.normal(eps_key, anchor.shape)
            if guidance == 'denoised':
                def endpoint_value(offsets):
                    args = (key, actor.apply, actor.params, steps, obs[None], alphas, hats, 1., repeats, True, noise[None])
                    if sampler == 'ddim':
                        output, _, states = ddim_trace(*args, ddim_steps, node_offsets=offsets[:-1, None])
                    else:
                        output, _, states = ddpm_trace(*args, node_offsets=offsets[:-1, None])
                    return critic(obs, output[0] + offsets[-1]).mean(), states[0, nodes]

                (q, actions), grad = jax.value_and_grad(endpoint_value, has_aux=True)(jnp.zeros((length+1, anchor.size)))
                return dict(actions=actions, values=jnp.broadcast_to(q, nodes.shape), gradients=grad[nodes], normalizer=normalizer)

            t = steps - jnp.array(_positions(steps-1))
            sigma = jnp.sqrt(1 - hats[t])[:, None]
            actions = jnp.sqrt(hats[t])[:, None] * anchor + sigma * noise
            q, grad = jax.vmap(jax.value_and_grad(lambda a: critic(obs, a).mean()))(actions)
            weight = sigma if guidance == 'soft' else 1.
            states = jnp.broadcast_to(obs, (len(t), *obs.shape))
            prediction = actor.apply(actor.params, states, actions, t[:, None],
                                     rngs={'dropout': key}, training=True)
            # L_guidance = mean(weight * grad_Q * predicted_noise) / Q_norm.
            return dict(actions=prediction, input_latents=actions, query_actions=actions,
                        values=q, gradients=-weight * grad / anchor.size, normalizer=normalizer)
        axes = (None, None, None, None, 0, 0, 0)

    elif method == 'bdpo':
        from doublemdp.agents.diffusion.bdpo.agent import get_target
        count, reduction, rho, solver, steps = settings

        def one(actor, q0, vt, obs, key, anchor):
            noise_key, key = jax.random.split(key)
            noise = jax.random.normal(noise_key, anchor.shape)
            obs = obs[None]
            repeat_obs = jnp.broadcast_to(obs[:, None], (1, count, obs.shape[-1]))

            def panel(t, panel_key):
                time = t.reshape(1, 1)
                xt = (jnp.sqrt(actor.alpha_hats[t]) * anchor + jnp.sqrt(1-actor.alpha_hats[t]) * noise)[None]
                key_out, outputs, _, next_times, _, _ = actor.onestep_sample(
                    panel_key, xt, obs, True, count, solver, False, time, actor.params)

                def value(displacement):
                    future = outputs + displacement
                    # get_target first averages the N draws within each head,
                    # then applies the configured ensemble reduction.
                    vt_key, inner = get_target(key_out, vt(repeat_obs, future, next_times), False, reduction, rho)
                    _, endpoint = get_target(vt_key, q0(repeat_obs, future), False, reduction, rho)
                    return jnp.where(t == 1, endpoint, inner).squeeze()

                q, gradient = jax.value_and_grad(value)(jnp.zeros_like(anchor))
                return outputs.mean(axis=(0, 1)), q, gradient

            times = steps - jnp.array(_positions(steps-1))
            actions, values, gradients = jax.vmap(panel)(times, jax.random.split(key, len(times)))
            return dict(actions=actions, values=values, gradients=gradients)
        axes = (None, None, None, 0, 0, 0)
    else:
        raise ValueError(method)
    return jax.jit(jax.vmap(one, in_axes=axes))


def _diffusion_ql(base, observations, keys, seed):
    import torch

    native = base.native
    actor = native.actor
    steps, dim = actor.n_timesteps, actor.action_dim
    rows = len(observations)
    # Each key owns its entire Brownian tape, independent of spatial batching.
    noise = np.stack([np.random.default_rng(k).standard_normal((steps+1, dim), dtype=np.float32) for k in keys])
    device = actor.betas.device
    noise = torch.from_numpy(noise).to(device)
    states = torch.as_tensor(observations, dtype=torch.float32, device=device)
    nodes = _positions(steps)
    with torch.enable_grad():
        current = noise[:, 0].requires_grad_(True)
        path = [current]
        for i, t in enumerate(reversed(range(steps))):
            time = torch.full((rows,), t, dtype=torch.long, device=device)
            mean, _, log_var = actor.p_mean_variance(current, time, states)
            current = mean + (t > 0) * (.5 * log_var).exp() * noise[:, i+1]
            path.append(current)
        path[-1] = path[-1].clamp(-actor.max_action, actor.max_action)
        heads = native.critic(states, path[-1])
        selected = int(np.random.default_rng(seed).integers(2))
        q = heads[selected].reshape(rows)
        other_abs = heads[1-selected].detach().abs().reshape(rows)
        queried = [path[i] for i in nodes]
        gradients = torch.autograd.grad(native.eta * q.sum(), queried)
    return dict(actions=torch.stack(queried, 1).detach().cpu().numpy(),
                values=np.broadcast_to(q.detach().cpu().numpy()[:, None], (rows, len(nodes))),
                gradients=torch.stack(gradients, 1).detach().cpu().numpy(),
                normalizer=other_abs.cpu().numpy())


def sample_probe(method, base, observations, keys, replay_actions, *, seed=0):
    """Return per-grid-point, per-draw samples and any detached denominator terms."""
    b, draws = keys.shape[:2]
    if method == 'rebrac':
        a, q, g = _jax_kernel(method, ())(base.actor, base.critic, observations)
        out = dict(actions=a[:, None], values=q[:, None], gradients=g[:, None])
        if base.config['normalize_q']:
            out['normalizer'] = np.abs(q)
        return {name: np.repeat(np.asarray(v)[:, None], draws, 1) for name, v in out.items()}

    states = np.repeat(observations, draws, axis=0)
    flat_keys = keys.reshape(-1, 2)
    if method == 'diffusion_ql':
        out = _diffusion_ql(base, states, flat_keys, seed)
    else:
        anchors = np.asarray(replay_actions).reshape(len(states), -1)
        if method == 'dac':
            n = base.native
            settings = (n.Q_guidance, n.sampler, n.T, n.ddim_step, n.num_last_repeats)
            models = (n.actor, n.policy_critic, n.alphas, n.alpha_hats)
        elif method == 'bdpo':
            cfg = base.cfg.critic
            settings = (cfg.num_samples, cfg.q_target, cfg.rho, cfg.solver, base.actor.steps)
            models = (base.actor, base.policy_q0, base.policy_vt)
        else:
            raise ValueError(f'Unknown diffusion actor diagnostic {method!r}')
        kernel = _jax_kernel(method, settings)
        if method == 'bdpo':
            # Each spatial draw expands to N denoising trials for every head and time.
            # Bound that inner dimension even at the default 128 grid points x 8 draws.
            limit = max(1, 16384 // (cfg.num_samples * cfg.ensemble_size * len(_positions(base.actor.steps-1))))
        else:
            limit = len(states)
        pieces = []
        for i in range(0, len(states), limit):
            block = slice(i, i+limit)
            result = kernel(*models, states[block], flat_keys[block], anchors[block])
            pieces.append({name: np.asarray(v) for name, v in result.items()})
        out = {name: np.concatenate([piece[name] for piece in pieces]) for name in pieces[0]}
    return {name: np.asarray(v).reshape((b, draws, *v.shape[1:])) for name, v in out.items()}
