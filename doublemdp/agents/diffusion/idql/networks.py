"""Independent Flax realization of IDQL's published LN-ResNet architecture.

Parameter scope names match the author's reference to permit direct numeric
checks. No source file with an undeclared license is bundled here.
"""
from typing import Callable
import flax.linen as nn
import jax
import jax.numpy as jnp


class MLP(nn.Module):
    hidden_dims: tuple
    activations: Callable = nn.relu
    activate_final: bool = False
    use_layer_norm: bool = False
    @nn.compact
    def __call__(self, inputs, training=False):
        h=nn.LayerNorm()(inputs) if self.use_layer_norm else inputs
        for index,width in enumerate(self.hidden_dims):
            h=nn.Dense(width,kernel_init=nn.initializers.xavier_uniform())(h)
            if self.activate_final or index<len(self.hidden_dims)-1:h=self.activations(h)
        return h


class MLPResNetBlock(nn.Module):
    width: int
    dropout: float
    layer_norm: bool
    @nn.compact
    def __call__(self,inputs,training=False):
        h=inputs
        if self.dropout:h=nn.Dropout(self.dropout)(h,deterministic=not training)
        if self.layer_norm:h=nn.LayerNorm()(h)
        h=nn.Dense(4*self.width)(h);h=nn.swish(h);h=nn.Dense(self.width)(h)
        skip=inputs if inputs.shape==h.shape else nn.Dense(self.width)(inputs)
        return skip+h


class MLPResNet(nn.Module):
    output_size: int
    blocks: int
    dropout: float
    layer_norm: bool
    width: int=256
    @nn.compact
    def __call__(self,inputs,training=False):
        init=nn.initializers.xavier_uniform()
        h=nn.Dense(self.width,kernel_init=init)(inputs)
        for _ in range(self.blocks):h=MLPResNetBlock(self.width,self.dropout,self.layer_norm)(h,training)
        return nn.Dense(self.output_size,kernel_init=init)(nn.swish(h))


class FourierFeatures(nn.Module):
    width: int
    @nn.compact
    def __call__(self,t):
        frequencies=self.param('kernel',nn.initializers.normal(.2),(self.width//2,t.shape[-1]),jnp.float32)
        phase=(2*jnp.pi*t)@frequencies.T
        return jnp.concatenate((jnp.cos(phase),jnp.sin(phase)),axis=-1)


class DDPM(nn.Module):
    action_dim: int
    time_dim: int
    blocks: int
    dropout: float
    layer_norm: bool
    @nn.compact
    def __call__(self,observations,noisy_actions,t,training=False):
        time_features=FourierFeatures(self.time_dim)(t)
        condition=MLP((2*self.time_dim,2*self.time_dim),nn.swish)(time_features,training)
        joined=jnp.concatenate((noisy_actions,observations,condition),axis=-1)
        return MLPResNet(self.action_dim,self.blocks,self.dropout,self.layer_norm)(joined,training)


class StateActionValue(nn.Module):
    widths: tuple
    @nn.compact
    def __call__(self,obs,action):
        h=MLP(self.widths,activate_final=True)(jnp.concatenate((obs,action),axis=-1))
        return nn.Dense(1,kernel_init=nn.initializers.xavier_uniform())(h)[...,0]


class StateValue(nn.Module):
    widths: tuple
    layer_norm: bool
    @nn.compact
    def __call__(self,obs):
        h=MLP(self.widths,activate_final=True,use_layer_norm=self.layer_norm)(obs)
        return nn.Dense(1,kernel_init=nn.initializers.xavier_uniform(),name='OutputVDense')(h)[...,0]


class Ensemble(nn.Module):
    widths: tuple
    count: int
    @nn.compact
    def __call__(self,obs,action):
        heads=nn.vmap(StateActionValue,variable_axes={'params':0},split_rngs={'params':True,'dropout':True},in_axes=None,out_axes=0,axis_size=self.count)
        return heads(self.widths)(obs,action)
