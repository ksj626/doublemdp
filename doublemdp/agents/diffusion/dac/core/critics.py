"""Extracted DAC e254357 (GPL-3.0); see docs/sources_simple_diffusion.md."""
from doublemdp.agents.diffusion.dac.core.types import Callable, Sequence, Optional, PRNGKey
import jax.numpy as jnp
from flax import linen as nn
from jax import random
from doublemdp.agents.diffusion.dac.core.mlp import MLP
from doublemdp.agents.diffusion.dac.core.initialization import orthogonal_init
from tensorflow_probability.substrates import jax as tfp
class QNet(nn.Module):
    # input concatenate(s, a) -> scalar
    hidden_dims: Sequence[int]
    activations: Callable[[jnp.ndarray], jnp.ndarray] = nn.relu
    layer_norm: bool = False
    dropout_rate: Optional[float] = None

    @nn.compact
    def __call__(self, observations: jnp.ndarray,
                 actions: jnp.ndarray) -> jnp.ndarray:
        inputs = jnp.concatenate([observations, actions], -1)
        critic = MLP((*self.hidden_dims, 1),
                     layer_norm=self.layer_norm,
                     dropout_rate=self.dropout_rate,
                     activations=self.activations)(inputs)

        return critic.squeeze()  # (B, 1) -> (B,)

class EnsembleQ(nn.Module):
    hidden_dims: Sequence[int]
    activations: Callable[[jnp.ndarray], jnp.ndarray] = nn.relu
    layer_norm: bool = False
    dropout_rate: Optional[float] = None
    num_qs: int = 2

    @nn.compact
    def __call__(self,
                 observations: jnp.ndarray,
                 actions: jnp.ndarray):
        VmapQ = nn.vmap(QNet,
                        variable_axes={'params': 0},
                        split_rngs={'params': True},
                        in_axes=None,
                        out_axes=0,
                        axis_size=self.num_qs)
        qs = VmapQ(hidden_dims=self.hidden_dims,
                   activations=self.activations,
                   dropout_rate=self.dropout_rate,
                   layer_norm=self.layer_norm,
                   )(observations, actions)

        return qs
