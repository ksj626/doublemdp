"""FQL source paired random crops, driven by checkpointed dataset RNG.

Native source: fql e8cd16eb490332924dfa2492097219f181765933,
utils/datasets.py; MIT license in FQL_LICENSE.txt. The two JAX crop kernels are
unchanged. Explicit RNG ownership and dictionary batch sizing are adapters.
"""
from functools import partial
import jax
import jax.numpy as jnp
import numpy as np


@partial(jax.jit, static_argnames=('padding',))
def random_crop(img,crop_from,padding):
    padded_img=jnp.pad(img,((padding,padding),(padding,padding),(0,0)),mode='edge')
    return jax.lax.dynamic_slice(padded_img,crop_from,img.shape)


@partial(jax.jit, static_argnames=('padding',))
def batched_random_crop(imgs,crop_froms,padding):
    return jax.vmap(random_crop,(0,0,None))(imgs,crop_froms,padding)


def augment_images(batch,rng,probability):
    """Source p_aug gate and paired crops; never advances an agent PRNG.

    ``rng`` is a NumPy RandomState owned and checkpointed by the data source.
    With probability0 the source still draws the gate; None consumes no RNG.
    The offsets are shared by obs/next_obs and across stacked channels. A copy
    of the batch tree is returned; immutable dataset storage is not changed.
    """
    if probability is None:return batch
    if not np.isfinite(probability) or not 0<=probability<=1:raise ValueError('p_aug must be in[0,1]')
    if rng.rand()>=probability:return batch
    padding=3;size=len(batch['actions'])
    crop_froms=rng.randint(0,2*padding+1,(size,2))
    crop_froms=np.concatenate([crop_froms,np.zeros((size,1),dtype=np.int64)],axis=1)
    def apply(value):
        if isinstance(value,dict):return {key:apply(item) for key,item in value.items()}
        return np.array(batched_random_crop(value,crop_froms,padding)) if len(value.shape)==4 else value
    result=dict(batch)
    for key in ('observations','next_observations'):result[key]=apply(batch[key])
    return result
