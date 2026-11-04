"""Custom RQL ablation: bootstrap from a random QAM SDE intermediate state.

The parent owns every loss, optimizer/target update and deployment operation.
Only V_target(s', x_0, 0) becomes V_target(s', x_k, k/F). See
docs/adjointer.md for the exact sampling convention and source attribution.
"""
import jax
import jax.numpy as jnp

from doublemdp.agents.flow.rql.agent import RQLAgent, get_config as rql_config
from .sde import sde_prefix


class AdjointerAgent(RQLAgent):
    @classmethod
    def create(cls, seed, ex_observations, ex_actions, config):
        return super().create(seed, ex_observations, ex_actions,
                              {**dict(config), "agent_name": "adjointer"})

    def bootstrap_state(self, observations, rng):
        batch_size, action_dim = self.config["batch_size"], self.config["action_dim"]
        steps = self.config["flow_steps"]
        # Preserve RQL's noise stream and every non-bootstrap RNG draw. Extra
        # streams are derived solely for this custom bootstrap construction.
        noise = jax.random.normal(rng, (batch_size, action_dim))
        k = jax.random.randint(jax.random.fold_in(rng, 1), (batch_size, 1), 0, steps)
        times = k.astype(noise.dtype) / steps

        def velocity(x, t):
            inputs = jnp.concatenate([observations, x, t], axis=-1)
            return self.network.select("target_actor")(inputs).mode()

        latent = sde_prefix(velocity, noise, k, jax.random.fold_in(rng, 2), steps)
        return jax.lax.stop_gradient(jnp.concatenate([observations, latent, times], axis=-1))


def get_config():
    config = rql_config()
    config.agent_name = "adjointer"
    return config
