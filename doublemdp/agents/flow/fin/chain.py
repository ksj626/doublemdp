"""Policy trajectories used by FIN's cross-transition inner-value learning.

The SDE is QAM's regularized Euler--Maruyama construction, as also used by
Adjointer. Its final interval uses ODE integration when an endpoint is needed
for candidate selection. Intermediate latents are never clipped.
"""
import jax
import jax.numpy as jnp


def reverse_flow(velocity, actions, times, flow_steps):
    """Reverse dataset endpoints from time 1 to ``times`` as in RQL.

    Each row takes F Euler steps of length (1-t)/F, using the current actor
    conditioned on its observation. The resulting critic inputs are detached;
    intermediate latents are not clipped. ``times`` has shape [..., 1].
    """
    if type(flow_steps) is not int or flow_steps < 1:
        raise ValueError('flow_steps must be a positive integer')
    dt = (1-times) / flow_steps

    def step(_, carry):
        x, time = carry
        return x - dt * velocity(x, time), time - dt

    latent, _ = jax.lax.fori_loop(
        0, flow_steps, step, (actions, jnp.ones_like(times)))
    return jax.lax.stop_gradient(latent)


def flow_prefix(velocity, noise, stop_steps, rng, flow_steps, chain='sde'):
    """Return detached policy states after integer stops in ``[0, F]``.

    ``velocity(x, t)`` is already conditioned on the next observation. ``noise``
    has shape ``[..., action_dim]``; integer stops may have the same leading
    shape, a trailing singleton, or a broadcastable prefix of that shape.
    For example, stops ``[B]`` are shared by candidates of noise ``[B,N,A]``.

    Each Brownian increment is keyed by its absolute integration index. For a
    fixed batch/candidate shape, a short prefix is identical when other rows
    continue farther. Callers generate valid integer stops; FIN's TD stops
    exclude F, while best-of-N ranking may request completed trajectories.
    """
    if type(flow_steps) is not int or flow_steps < 1:
        raise ValueError('flow_steps must be a positive integer')
    if chain not in ('ode', 'sde'):
        raise ValueError("bootstrap_chain must be 'ode' or 'sde'")
    stops = jnp.asarray(stop_steps)
    if not jnp.issubdtype(stops.dtype, jnp.integer):
        raise ValueError('flow-chain stop_steps must contain integers')
    while stops.ndim < noise.ndim:
        stops = stops[..., None]
    stops = jnp.broadcast_to(stops, noise.shape[:-1] + (1,))
    dt = 1.0 / flow_steps

    def step(i, x):
        t = jnp.full_like(x[..., :1], i * dt)
        v = velocity(x, t)
        if chain == 'ode':
            proposal = x + dt * v
        else:
            sigma = jnp.sqrt(2 * (1 - t + dt) / (t + dt))
            z = jax.random.normal(jax.random.fold_in(rng, i), x.shape)
            proposal = x + dt * (2 * v - x / (t + dt))
            proposal = proposal + jnp.sqrt(dt) * sigma * z
            # QAM closes its SDE chain with a deterministic ODE interval.
            proposal = jnp.where(i == flow_steps - 1, x + dt * v, proposal)
        return jnp.where(i < stops, proposal, x)

    result = jax.lax.fori_loop(0, jnp.max(stops), step, noise)
    return jax.lax.stop_gradient(result)
