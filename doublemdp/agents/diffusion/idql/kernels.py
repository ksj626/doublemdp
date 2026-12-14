"""Independent IDQL equations, numerically checked against author revision7582571.

The corrected author's deployment is greedy over diffusion behavior candidates;
no online collection, advantage-weighted actor surrogate, or policy Q guidance.
"""
from functools import partial
import flax.struct as struct
from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
import numpy as np
import optax
from doublemdp.agents.diffusion.idql.networks import DDPM,Ensemble,StateValue
from doublemdp.agents.simple._image import with_encoder


def beta_schedule(kind,steps):
    if kind=='linear':return jnp.linspace(1e-4,2e-2,steps)
    if kind=='vp':
        k=jnp.arange(1,steps+1)
        return 1-jnp.exp(-.1/steps-.5*9.9*(2*k-1)/steps**2)
    if kind=='cosine':
        phase=jnp.linspace(0,steps,steps+1)/steps
        curve=jnp.cos((phase+.008)/1.008*jnp.pi*.5)**2
        curve=curve/curve[0]
        return jnp.clip(1-curve[1:]/curve[:-1],0,.999)
    raise ValueError(kind)


@partial(jax.jit,static_argnames=('apply_fn','steps','action_dim','repeats','clip'))
def sample_diffusion(apply_fn,params,rng,observations,alphas,products,betas,temperature,*,steps,action_dim,repeats,clip):
    def transition(carry,t):
        z,key=carry
        predicted=apply_fn({'params':params},observations,z,jnp.full((len(observations),1),t),training=False)
        z=(z-((1-alphas[t])/jnp.sqrt(1-products[t]))*predicted)/jnp.sqrt(alphas[t])
        key,noise_key=jax.random.split(key)
        noise=jax.random.normal(noise_key,z.shape)
        z=z+(t>0)*jnp.sqrt(betas[t])*(temperature*noise)
        return (jnp.clip(z,-1,1) if clip else z,key),None
    prior_key,rng=jax.random.split(rng)
    initial=jax.random.normal(prior_key,(len(observations),action_dim))
    carry,_=jax.lax.scan(transition,(initial,rng),jnp.arange(steps-1,-1,-1))
    for _ in range(repeats):carry,_=transition(carry,0)
    return jnp.clip(carry[0],-1,1),carry[1]


class IDQLState(struct.PyTreeNode):
    rng: object
    score_model: object
    target_score_model: object
    critic: object
    target_critic: object
    value: object
    alphas: object
    alpha_hats: object
    betas: object
    config: object=struct.field(pytree_node=False)
    N: int=struct.field(pytree_node=False)
    action_dim: int=struct.field(pytree_node=False)

    @classmethod
    def create(cls,seed,observation_space,action_space,encoder_spec=None,**cfg):
        rng,actor_key,critic_key,value_key=jax.random.split(jax.random.PRNGKey(seed),4)
        obs=jnp.asarray(observation_space.sample())[None];actions=jnp.asarray(action_space.sample())[None]
        actor=DDPM(actions.shape[-1],cfg['time_dim'],cfg['actor_num_blocks'],cfg['actor_dropout_rate'],cfg['actor_layer_norm'])
        actor=with_encoder(actor,encoder_spec)
        params=actor.init(actor_key,obs,actions,jnp.zeros((1,1)))['params']
        lr=cfg['actor_lr']
        if cfg['decay_steps'] is not None:lr=optax.cosine_decay_schedule(lr,cfg['decay_steps'])
        score=TrainState.create(apply_fn=actor.apply,params=params,tx=optax.adamw(lr))
        idle=optax.GradientTransformation(lambda _:None,lambda _:None)
        score_target=TrainState.create(apply_fn=actor.apply,params=params,tx=idle)
        q_net=with_encoder(Ensemble(tuple(cfg['critic_hidden_dims']),cfg['num_qs']),encoder_spec);qp=q_net.init(critic_key,obs,actions)['params']
        critic=TrainState.create(apply_fn=q_net.apply,params=qp,tx=optax.adam(cfg['critic_lr']))
        q_target=TrainState.create(apply_fn=q_net.apply,params=qp,tx=idle)
        v_net=with_encoder(StateValue(tuple(cfg['critic_hidden_dims']),cfg['value_layer_norm']),encoder_spec)
        value=TrainState.create(apply_fn=v_net.apply,params=v_net.init(value_key,obs)['params'],tx=optax.adam(cfg['value_lr']))
        betas=beta_schedule(cfg['beta_schedule'],cfg['T']);alphas=1-betas
        products=jnp.array([jnp.prod(alphas[:i+1]) for i in range(cfg['T'])])
        return cls(rng,score,score_target,critic,q_target,value,alphas,products,betas,tuple(sorted(cfg.items())),cfg['N'],actions.shape[-1])

    @jax.jit
    def update(self,batch):
        cfg=dict(self.config);rng=self.rng;data_actions=batch['actions'];obs=batch['observations']
        key,rng=jax.random.split(rng);t=jax.random.randint(key,(len(data_actions),),0,cfg['T'])
        key,rng=jax.random.split(rng);noise=jax.random.normal(key,data_actions.shape)
        levels=self.alpha_hats[t,None]
        corrupted=jnp.sqrt(levels)*data_actions+jnp.sqrt(1-levels)*noise
        dropout_key,rng=jax.random.split(rng)
        def behavior_loss(params):
            prediction=self.score_model.apply_fn({'params':params},obs,corrupted,t[:,None],training=True,rngs={'dropout':dropout_key})
            return jnp.mean(jnp.sum(jnp.square(prediction-noise),axis=-1))
        actor_loss,grad=jax.value_and_grad(behavior_loss)(self.score_model.params)
        score=self.score_model.apply_gradients(grads=grad)
        target_score=self.target_score_model.replace(params=optax.incremental_update(score.params,self.target_score_model.params,cfg['actor_tau']))
        q_data=self.target_critic.apply_fn({'params':self.target_critic.params},obs,data_actions).min(0)
        def expectile_objective(params):
            v=self.value.apply_fn({'params':params},obs);delta=q_data-v
            weights=jnp.where(delta>0,cfg['critic_hyperparam'],1-cfg['critic_hyperparam'])
            return jnp.mean(weights*jnp.square(delta)),jnp.mean(v)
        (value_loss,v_mean),grad=jax.value_and_grad(expectile_objective,has_aux=True)(self.value.params)
        value=self.value.apply_gradients(grads=grad)
        next_value=value.apply_fn({'params':value.params},batch['next_observations'])
        target=batch['rewards']+cfg['discount']*batch['masks']*next_value
        def bellman_objective(params):
            q=self.critic.apply_fn({'params':params},obs,data_actions)
            return jnp.mean(jnp.square(q-target)),jnp.mean(q)
        (critic_loss,q_mean),grad=jax.value_and_grad(bellman_objective,has_aux=True)(self.critic.params)
        critic=self.critic.apply_gradients(grads=grad)
        target_q=self.target_critic.replace(params=optax.incremental_update(critic.params,self.target_critic.params,cfg['tau']))
        return self.replace(rng=rng,score_model=score,target_score_model=target_score,value=value,critic=critic,target_critic=target_q),dict(actor_loss=actor_loss,value_loss=value_loss,v=v_mean,critic_loss=critic_loss,q=q_mean)

    @jax.jit
    def update_actor(self,batch):
        cfg=dict(self.config);rng=self.rng;data_actions=batch['actions'];obs=batch['observations']
        key,rng=jax.random.split(rng);t=jax.random.randint(key,(len(data_actions),),0,cfg['T'])
        key,rng=jax.random.split(rng);noise=jax.random.normal(key,data_actions.shape)
        levels=self.alpha_hats[t,None]
        corrupted=jnp.sqrt(levels)*data_actions+jnp.sqrt(1-levels)*noise
        dropout_key,rng=jax.random.split(rng)
        def behavior_loss(params):
            prediction=self.score_model.apply_fn({'params':params},obs,corrupted,t[:,None],training=True,rngs={'dropout':dropout_key})
            return jnp.mean(jnp.sum(jnp.square(prediction-noise),axis=-1))
        actor_loss,grad=jax.value_and_grad(behavior_loss)(self.score_model.params)
        score=self.score_model.apply_gradients(grads=grad)
        target_score=self.target_score_model.replace(params=optax.incremental_update(score.params,self.target_score_model.params,cfg['actor_tau']))
        return self.replace(rng=rng,score_model=score,target_score_model=target_score),dict(actor_loss=actor_loss)

    @jax.jit
    def update_iql(self,batch):
        cfg=dict(self.config);data_actions=batch['actions'];obs=batch['observations']
        q_data=self.target_critic.apply_fn({'params':self.target_critic.params},obs,data_actions).min(0)
        def expectile_objective(params):
            v=self.value.apply_fn({'params':params},obs);delta=q_data-v
            weights=jnp.where(delta>0,cfg['critic_hyperparam'],1-cfg['critic_hyperparam'])
            return jnp.mean(weights*jnp.square(delta)),jnp.mean(v)
        (value_loss,v_mean),grad=jax.value_and_grad(expectile_objective,has_aux=True)(self.value.params)
        value=self.value.apply_gradients(grads=grad)
        next_value=value.apply_fn({'params':value.params},batch['next_observations'])
        target=batch['rewards']+cfg['discount']*batch['masks']*next_value
        def bellman_objective(params):
            q=self.critic.apply_fn({'params':params},obs,data_actions)
            return jnp.mean(jnp.square(q-target)),jnp.mean(q)
        (critic_loss,q_mean),grad=jax.value_and_grad(bellman_objective,has_aux=True)(self.critic.params)
        critic=self.critic.apply_gradients(grads=grad)
        target_q=self.target_critic.replace(params=optax.incremental_update(critic.params,self.target_critic.params,cfg['tau']))
        return self.replace(value=value,critic=critic,target_critic=target_q),dict(value_loss=value_loss,v=v_mean,critic_loss=critic_loss,q=q_mean)

    def eval_actions(self,observation):
        cfg=dict(self.config);obs=jnp.repeat(jnp.asarray(observation)[None],self.N,axis=0)
        action_dim=self.action_dim
        candidates,rng=sample_diffusion(self.score_model.apply_fn,self.target_score_model.params,self.rng,obs,self.alphas,self.alpha_hats,self.betas,cfg['ddpm_temperature'],steps=cfg['T'],action_dim=action_dim,repeats=cfg['M'],clip=cfg['clip_sampler'])
        rng,_=jax.random.split(rng)
        qs=(self.target_critic.predict(obs,candidates) if hasattr(self.target_critic,'predict') else self.target_critic.apply_fn({'params':self.target_critic.params},obs,candidates)).min(0)
        return np.asarray(candidates[jnp.argmax(qs)]),self.replace(rng=rng)
