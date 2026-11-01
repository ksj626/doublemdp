"""Trainable CNN extension for new image ports, separate from native profiles."""
import numpy as np
import flax.linen as nn
import jax.numpy as jnp


class ImageEncoder(nn.Module):
    shape: tuple
    state_dim: int
    features: int=64
    channels: tuple=(16,32,32)
    @nn.compact
    def __call__(self,packed):
        count=int(np.prod(self.shape));pixels=packed[...,:count].reshape((*packed.shape[:-1],*self.shape))
        h=pixels/255.
        for width in self.channels:h=nn.relu(nn.Conv(width,(3,3),strides=(2,2),padding='SAME')(h))
        h=h.reshape((*packed.shape[:-1],-1))
        h=nn.Dense(self.features)(h);h=nn.tanh(nn.LayerNorm()(h))
        if self.state_dim:h=jnp.concatenate((h,packed[...,count:]),axis=-1)
        return h


class EncodedNetwork(nn.Module):
    base: nn.Module
    shape: tuple
    state_dim: int
    features: int=64
    channels: tuple=(16,32,32)
    @nn.compact
    def __call__(self,observations,*args,**kwargs):
        embedding=ImageEncoder(self.shape,self.state_dim,self.features,self.channels)(observations)
        return self.base(embedding,*args,**kwargs)


def with_encoder(network,spec):
    if spec is None:return network
    return EncodedNetwork(network,tuple(spec['pixels']),spec['state_dim'],spec['features'],tuple(spec['channels']))
