"""Shared CrossQ normalization and critic building blocks for JAX agents."""
from typing import Any, Sequence
import flax.linen as nn
import jax
import jax.numpy as jnp


class BatchRenorm(nn.Module):
    """CrossQ Batch Renormalization, with checkpointed running statistics.

    The mixed current/next batch must be supplied in one training call. Actor
    and evaluation calls use running statistics and never update this state.
    """
    momentum: float = 0.99
    epsilon: float = 0.001
    warmup: int = 100000

    @nn.compact
    def __call__(self, x, training=False):
        mean = self.variable('batch_stats', 'mean', jnp.zeros, (x.shape[-1],))
        var = self.variable('batch_stats', 'var', jnp.ones, (x.shape[-1],))
        count = self.variable('batch_stats', 'count', lambda: jnp.array(0, jnp.int32))
        scale = self.param('scale', nn.initializers.ones, (x.shape[-1],))
        bias = self.param('bias', nn.initializers.zeros, (x.shape[-1],))
        if training:
            axes = tuple(range(x.ndim - 1))
            batch_mean = jnp.mean(x, axis=axes)
            # Author implementation uses Flax fast variance (clipped for roundoff).
            batch_var = jnp.maximum(jnp.mean(jnp.square(x), axis=axes) - jnp.square(batch_mean), 0)
            std = jnp.sqrt(batch_var + self.epsilon)
            running_std = jnp.sqrt(var.value + self.epsilon)
            r = jax.lax.stop_gradient(jnp.clip(std / running_std, 1/3, 3))
            d = jax.lax.stop_gradient(jnp.clip((batch_mean - mean.value) / running_std, -5, 5))
            active = (count.value >= self.warmup) & (not self.is_initializing())
            # Match the released CrossQ implementation, including epsilon's
            # position. The textbook affine correction differs at low variance.
            # At an exactly constant feature sqrt(var) has undefined derivative;
            # choose its zero subgradient without changing the forward value.
            raw_std = jnp.where(batch_var > 0, jnp.sqrt(jnp.where(batch_var > 0, batch_var, 1)), 0)
            custom_mean = jnp.where(active, batch_mean - d * raw_std / r, batch_mean)
            custom_var = jnp.where(active, batch_var / jnp.square(r), batch_var)
            normalized = (x - custom_mean) / jnp.sqrt(custom_var + self.epsilon)
            if not self.is_initializing():
                mean.value = self.momentum * mean.value + (1-self.momentum) * batch_mean
                var.value = self.momentum * var.value + (1-self.momentum) * batch_var
                count.value = count.value + jnp.array(1, jnp.int32)
        else:
            normalized = (x - mean.value) / jnp.sqrt(var.value + self.epsilon)
        return normalized * scale + bias


class _CrossQHead(nn.Module):
    hidden_dims: Sequence[int]
    momentum: float
    epsilon: float
    warmup: int
    activation: Any = nn.relu

    @nn.compact
    def __call__(self, x, training=False):
        x = BatchRenorm(self.momentum, self.epsilon, self.warmup)(x, training)
        for size in self.hidden_dims:
            x = nn.Dense(size)(x)
            x = self.activation(x)
            x = BatchRenorm(self.momentum, self.epsilon, self.warmup)(x, training)
        return nn.Dense(1)(x)[..., 0]


class CrossQCritic(nn.Module):
    """Normalized heads preserving configured ensemble size and hidden widths.

    This is a target-learning port: it does not silently adopt SAC's actor,
    2048-wide critics, optimizer beta1, or policy-delay settings.
    """
    hidden_dims: Sequence[int]
    num_ensembles: int = 2
    encoder: Any = None
    momentum: float = 0.99
    epsilon: float = 0.001
    warmup: int = 100000
    activation: Any = nn.relu

    @nn.compact
    def __call__(self, *inputs, training=False, actions=None, **kwargs):
        values = list(inputs)
        if actions is not None:
            values.append(actions)
        if self.encoder is not None:
            values[0] = self.encoder(values[0])
        x = jnp.concatenate(values, axis=-1) if len(values) > 1 else values[0]
        heads = nn.vmap(_CrossQHead, variable_axes={'params': 0, 'batch_stats': 0},
                        split_rngs={'params': True}, in_axes=(None, None),
                        out_axes=0, axis_size=self.num_ensembles)
        return heads(self.hidden_dims, self.momentum, self.epsilon, self.warmup, self.activation)(x, training)
