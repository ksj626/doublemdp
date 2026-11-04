"""Prefix of QAM's regularized Euler–Maruyama trajectory.

Forward-step equations adapted from agents/flow/qam/native.py:adj_matching
(MIT; ../QAM_LICENSE.txt). No adjoint objective is added to RQL.
"""
import jax
import jax.numpy as jnp


def sde_prefix(velocity, noise, stop_steps, rng, flow_steps):
    """Advance each row to its integer stop in [0, F-1], without clipping.

    ``velocity(x, t)`` is already conditioned on the next observation. The
    initial noise, stopping times and Brownian increments use separate keys.
    Only a batch's longest prefix is evaluated; finished rows stay frozen.
    F-1 is the latest stop, so QAM's final ODE interval is never entered.
    """
    dt = 1.0 / flow_steps
    stops = jnp.asarray(stop_steps).reshape(noise.shape[:-1] + (1,))

    def step(i, x):
        t = jnp.full_like(x[..., :1], i * dt)
        sigma = jnp.sqrt(2 * (1 - t + dt) / (t + dt))
        z = jax.random.normal(jax.random.fold_in(rng, i), x.shape)
        proposal = x + dt * (2 * velocity(x, t) - x / (t + dt))
        proposal = proposal + jnp.sqrt(dt) * sigma * z
        return jnp.where(i < stops, proposal, x)

    return jax.lax.stop_gradient(jax.lax.fori_loop(0, jnp.max(stops), step, noise))
