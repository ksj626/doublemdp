"""Read-only retained states from the independently implemented IDQL sampler."""
from functools import partial
import jax
import jax.numpy as jnp

@partial(jax.jit,static_argnames=('apply_fn','steps','action_dim','repeats','clip'))
def sample_diffusion_trace(apply_fn,params,rng,observations,alphas,products,betas,temperature,*,steps,action_dim,repeats,clip):
    def transition(carry,t):
        z,key=carry
        predicted=apply_fn({'params':params},observations,z,jnp.full((len(observations),1),t),training=False)
        z=(z-((1-alphas[t])/jnp.sqrt(1-products[t]))*predicted)/jnp.sqrt(alphas[t])
        key,noise_key=jax.random.split(key)
        noise=jax.random.normal(noise_key,z.shape)
        z=z+(t>0)*jnp.sqrt(betas[t])*(temperature*noise)
        z=jnp.clip(z,-1,1) if clip else z
        return (z,key),z
    prior_key,rng=jax.random.split(rng)
    initial=jax.random.normal(prior_key,(len(observations),action_dim))
    carry,states=jax.lax.scan(transition,(initial,rng),jnp.arange(steps-1,-1,-1))
    states=jnp.concatenate([initial[None],states],axis=0)
    for _ in range(repeats):
        carry,extra=transition(carry,0)
        states=jnp.concatenate([states,extra[None]],axis=0)
    return jnp.clip(carry[0],-1,1),carry[1],jnp.swapaxes(states,0,1)

