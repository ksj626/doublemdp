"""Native deterministic ReBRAC. Successor dataset actions are required."""
from functools import partial
import jax
import jax.numpy as jnp
import numpy as np
import optax
from doublemdp.agents.simple.rebrac import native
from doublemdp.agents.simple._image import with_encoder
from doublemdp.agents.simple._adapter import JaxAdapter, numeric_batch, observations_array
from doublemdp.agents.common.target_learning import options, enabled


def default_config():
    return dict(actor_learning_rate=1e-3,critic_learning_rate=1e-3,hidden_dim=256,
      actor_n_hiddens=3,critic_n_hiddens=3,gamma=.99,tau=.005,actor_bc_coef=1.,critic_bc_coef=1.,
      actor_ln=False,critic_ln=True,policy_noise=.2,noise_clip=.5,policy_freq=2,normalize_q=True,
      num_updates_on_epoch=1000)


@partial(jax.jit, static_argnames=('full','config'))
def update_native(rng,actor,critic,batch,*,full,config):
    cfg=dict(config)
    metrics=native.Metrics.create(['critic_loss','q_min','actor_loss','bc_mse_policy','bc_mse_random','action_mse'])
    params={k:cfg[k] for k in ('gamma','actor_bc_coef','critic_bc_coef','tau','policy_noise','noise_clip')}
    if full:
        result=native.update_td3(rng,actor,critic,batch,metrics,normalize_q=cfg['normalize_q'],**params)
    else:
        result=native.update_td3_no_targets(rng,actor,critic,batch,metrics=metrics,**params)
    rng,actor,critic,metrics=result
    info={k:v[0]/jnp.maximum(v[1],1) for k,v in metrics.accumulators.items()}
    return rng,actor,critic,info


@partial(jax.jit, static_argnames=('apply_fn',))
def sample_native(apply_fn,params,observations):
    # Pinned main() compiles the complete actor_action_fn with dynamic params.
    return apply_fn(params,observations)


class ReBRACAgent(JaxAdapter):
    model_names=('actor','critic')
    @classmethod
    def create(cls,seed,observations,actions,config=None):
        cfg=default_config();cfg.update(config or {})
        cfg.pop("image_encoder",None)
        obj=cls();obj._init_adapter(cfg,observations,actions)
        obj.rng,ak,ck=jax.random.split(jax.random.PRNGKey(seed),3)
        obs=observations_array(observations)[:1]; act=jnp.asarray(actions)[:1]
        actor=native.DetActor(act.shape[-1],cfg['hidden_dim'],cfg['actor_ln'],cfg['actor_n_hiddens'])
        actor=with_encoder(actor,obj.observation_spec)
        params=actor.init(ak,obs)
        obj.actor=native.ActorTrainState.create(apply_fn=actor.apply,params=params,target_params=params,tx=optax.adam(cfg['actor_learning_rate']))
        critic=native.EnsembleCritic(cfg['hidden_dim'],2,cfg['critic_ln'],cfg['critic_n_hiddens'])
        critic=with_encoder(critic,obj.observation_spec)
        params=critic.init(ck,obs,act)
        obj.critic=native.CriticTrainState.create(apply_fn=critic.apply,params=params,target_params=params,tx=optax.adam(cfg['critic_learning_rate']))
        if enabled(cfg):
            from doublemdp.agents.simple.target_variants import convert_model
            obj.critic=convert_model(critic,params['params'],obj.critic.tx,obj.config,ck,(obs,act),
                                     (cfg['hidden_dim'],)*cfg['critic_n_hiddens'],2)
        return obj

    def update(self,batch):
        if 'next_actions' not in batch:raise ValueError('ReBRAC requires recorded next_actions.')
        if 'next_action_valid' in batch:
            invalid=(np.asarray(batch['next_action_valid']).reshape(-1)==0)&(np.asarray(batch['masks']).reshape(-1)>0)
            if invalid.any():raise ValueError('ReBRAC cannot bootstrap a row without a valid recorded successor action; filter such rows explicitly.')
        b=numeric_batch(batch)
        nb=dict(states=b['observations'],actions=b['actions'],next_states=b['next_observations'],
                next_actions=jnp.asarray(batch['next_actions']),rewards=b['rewards'],dones=1-b['masks'])
        # Original delay schedule restarts each epoch and updates the actor at index zero.
        full=(self.counters['updates']%self.config['num_updates_on_epoch'])%self.config['policy_freq']==0
        cfg={k:v for k,v in self.config.items() if k not in ('image_encoder','target_learning')}
        if enabled(self.config):
            from doublemdp.agents.simple.target_variants import update_rebrac
            cfg.update(options(self.config))
            self.rng,self.actor,self.critic,info=update_rebrac(self.rng,self.actor,self.critic,nb,full=full,config=tuple(sorted(cfg.items())),outer_step=self.counters['updates'])
        else:
            self.rng,self.actor,self.critic,info=update_native(self.rng,self.actor,self.critic,nb,full=full,config=tuple(sorted(cfg.items())))
        self._count(b,actor=int(full),critic=int(np.asarray(info.get('critic_inner_steps',1))))
        return self,{k:float(np.asarray(v).mean()) for k,v in info.items() if full or k in ('critic_loss','q_min','target_regularizer','critic_inner_steps')}

    def sample_actions(self,observations,seed=None,**kwargs):
        return np.asarray(sample_native(self.actor.apply_fn,self.actor.params,observations_array(observations)))

    def inference_cost(self,**kwargs):return dict(candidate_count=1,actor_calls=1,nfe=1,critic_evaluations=0)
