"""Instrument actual native deployment recurrences without changing decisions.

Latents have axes (..., inner_step, candidate, flattened_action). They are
unclipped flow states; candidate_actions are terminal clipped actions. FQL's
student has no inner trajectory and therefore exposes only noise and action.
"""
import jax
import jax.numpy as jnp


def one(agent, observations, key):
    """One observation, using the exact key splitting in each native sampler."""
    native=agent.native; cfg=agent.config; method=agent.method
    dim=agent.action_dim*agent.action_chunk_length
    if method in ('shourcut', 'mvp', 'ce_dmd', 'e_dmd', 'direct_dmd', 'fm_dmd', 'local_dmd', 'paired_dmd',
                  'direct_qflow_dmd', 'fake_dmd'):
        return native.deployment_trace(observations, key)
    if method=='fql':
        action_key,_=jax.random.split(key)
        noise=jax.random.normal(action_key,(dim,))
        raw=native.network.select('actor_onestep_flow')(observations,noise)
        return dict(noise=noise,raw_actions=raw,actions=native.sample_actions(observations,seed=key))
    if method=='qsm_offline_port':
        noise_key,sampler_key=jax.random.split(key)
        _,carry_key=jax.random.split(sampler_key)
        x=jax.random.normal(noise_key,(1,dim));path=[x[0]];eps=[];noises=[]
        obs=observations[None]
        for t in range(cfg['diffusion_steps'],0,-1):
            prediction=native.network.select('actor')(obs,x,jnp.ones((1,1))*t)
            x=1/jnp.sqrt(native.alphas[t])*(x-(1-native.alphas[t])/jnp.sqrt(1-native.alpha_hats[t])*prediction)
            carry_key,z_key=jax.random.split(carry_key)
            z=jax.random.normal(z_key,x.shape)
            x=jnp.clip(x+(t>1)*jnp.sqrt(1-native.alphas[t])*z,-1,1)
            path.append(x[0]);eps.append(prediction[0]);noises.append(z[0])
        return dict(latents=jnp.stack(path)[:,None,:],candidate_actions=x,
                    actions=x[0],selected_index=jnp.array(0),
                    denoiser_predictions=jnp.stack(eps),noise_tape=jnp.stack(noises),
                    times=jnp.arange(cfg['diffusion_steps'], -1,-1))
    if method=='ifql':
        action_key,_=jax.random.split(key);count=cfg['num_samples']
        encoded=native.network.select('actor_flow_encoder')(observations) if cfg['encoder'] else observations
        obs=jnp.repeat(encoded[None],count,axis=0)
        original=jnp.repeat(observations[None],count,axis=0)
        names=['actor_flow'];encoded_flag=True
    elif method=='qam':
        action_key,_=jax.random.split(key);count=cfg['best_of_n']
        obs=jnp.repeat(observations[None],count,axis=0);original=obs
        names=['actor_slow'] if cfg['inv_temp']==0 else (['actor_slow','actor_fast'] if cfg['residual'] else ['actor_fast'])
        encoded_flag=False
    elif method in ('fbrac', 'fin'):
        action_key=key;count=cfg['best_of_n'];obs=jnp.repeat(observations[None],count,axis=0);original=obs
        names=['actor_flow'];encoded_flag=True
    elif method=='qflow_advanced':
        action_key=key;count=cfg['best_of_n'];obs=jnp.repeat(observations[None],count,axis=0);original=obs
        names=['actor_bc_flow'];encoded_flag=True
    elif method=='qflow':
        action_key,_=jax.random.split(key);count=1;obs=observations;original=observations
        names=['actor_bc_flow'];encoded_flag=False
    else:
        raise ValueError(method)
    # Standard Q-Flow draws a vector; adding a candidate axis before drawing
    # changes no shape-independent random bits, but preserve literal shape.
    x=jax.random.normal(action_key,(dim,) if method=='qflow' else (count,dim))
    path=[x];velocity=[]
    for i in range(cfg['flow_steps']):
        t=jnp.full(x.shape[:-1]+(1,),i/cfg['flow_steps'])
        v=sum(native.network.select(name)(obs,x,t,**({'is_encoded':True} if encoded_flag else {})) for name in names)
        velocity.append(v);x=x+v/cfg['flow_steps'];path.append(x)
    candidates=jnp.clip(x,-1,1)
    if method=='qflow':
        selected=jnp.array(0);q=native.network.select('critic')(original,candidates).mean(axis=0)[None]
        actions=candidates;candidates=candidates[None];path=[x[None] for x in path];velocity=[x[None] for x in velocity]
    else:
        values=native.network.select('critic')(original,candidates)
        q=values.min(axis=0) if method=='ifql' else values.mean(axis=0)
        selected=jnp.argmax(q);actions=candidates[selected]
    result = dict(latents=jnp.stack(path),velocities=jnp.stack(velocity),
                times=jnp.arange(cfg['flow_steps']+1)/cfg['flow_steps'],
                candidate_actions=candidates,candidate_q=q,selected_index=selected,actions=actions)
    if method == 'fin':
        result['native_inner_values'] = jnp.stack([
            native.network.select('critic')(original, x, jnp.full(x.shape[:-1]+(1,), i/cfg['flow_steps']))
            for i, x in enumerate(path)])
    return result


def sample_trace(agent,observations,key):
    observations=jnp.asarray(observations)
    if observations.ndim==len(agent.observation_shape):
        result=one(agent,observations,key)
    else:
        # Native FQL/QAM/QSM/Qflow sample one tensor of initial noise for a batch,
        # not split keys per row. Preserve this exactly by instrumenting each row
        # through a batched native trace below rather than pretending vmap parity.
        if agent.method!='ifql':
            raise ValueError('Native trace currently accepts one observation; use explicit per-state keys for diagnostic batches')
        keys=jax.random.split(key,len(observations))
        result=jax.vmap(lambda o,k:one(agent,o,k))(observations,keys)
    if agent.action_chunk_length>1:
        result['actions']=result['actions'].reshape(result['actions'].shape[:-1]+(agent.action_chunk_length,agent.action_dim))
    return result
