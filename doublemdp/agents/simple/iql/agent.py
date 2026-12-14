"""Original author IQL (09d7002), distinct from the FQL benchmark port."""
import jax
import jax.numpy as jnp
import numpy as np
from doublemdp.agents.simple.iql import native
from doublemdp.agents.simple._adapter import JaxAdapter, numeric_batch, observations_array
from doublemdp.agents.common.target_learning import options, enabled


def default_config(task='halfcheetah-medium-v2'):
    cfg = dict(actor_lr=3e-4, value_lr=3e-4, critic_lr=3e-4, hidden_dims=[256,256],
               discount=.99, tau=.005, expectile=.7, temperature=3., dropout_rate=None,
               max_steps=1000000, opt_decay_schedule='cosine')
    if 'antmaze' in task: cfg.update(expectile=.9, temperature=10.)
    if 'kitchen' in task or task.split('-')[0] in ('pen','hammer','door','relocate'): cfg.update(temperature=.5, dropout_rate=.1)
    return cfg


class IQLAgent(JaxAdapter):
    model_names = ('actor','critic','value','target_critic')
    @classmethod
    def create(cls, seed, observations, actions, config=None):
        cfg=default_config(); cfg.update(config or {}); cfg['hidden_dims']=tuple(cfg['hidden_dims'])
        cfg.pop("image_encoder",None)
        obj=cls(); obj._init_adapter(cfg, observations, actions)
        native_cfg={k:v for k,v in cfg.items() if k!='target_learning'}
        obj.native=native.Learner(seed, observations_array(observations)[:1], np.asarray(actions)[:1], encoder_spec=obj.observation_spec, **native_cfg)
        if enabled(cfg):
            from doublemdp.agents.simple.target_variants import convert_model
            learner=obj.native;obs=observations_array(observations)[:1];act=jnp.asarray(actions)[:1]
            keys=jax.random.split(jax.random.fold_in(jax.random.PRNGKey(seed),773),2)
            for name,inputs,heads,key in (('critic',(obs,act),2,keys[0]),('value',(obs,),1,keys[1])):
                model=getattr(learner,name)
                setattr(learner,name,convert_model(model.apply_fn,model.params,model.tx,obj.config,key,inputs,cfg['hidden_dims'],heads))
            learner.target_critic=learner.critic
        return obj

    def update(self, batch):
        b=numeric_batch(batch)
        if enabled(self.config):
            from doublemdp.agents.simple.target_variants import update_iql_values
            learner=self.native;old_critic=learner.critic
            target_cfg=options(self.config)
            if target_cfg['mode']=='crossq':
                key=jax.random.fold_in(learner.rng,774)
                next_actions=jnp.clip(learner.actor(b['next_observations']).sample(seed=key),-1,1)
            else:next_actions=b['actions']
            target_cfg.update(expectile=self.config['expectile'],discount=self.config['discount'])
            learner.critic,learner.value,info=update_iql_values(
                learner.critic,learner.value,b,next_actions,config=tuple(sorted(target_cfg.items())),
                q_scale=2.,outer_step=self.counters['updates'])
            key,learner.rng=jax.random.split(learner.rng)
            learner.actor,actor_info=native.awr_update_actor(key,learner.actor,old_critic,learner.value,native.Batch(**b),self.config['temperature'])
            learner.target_critic=learner.critic
            info.update(actor_info)
        else:info=self.native.update(native.Batch(**b))
        inner_steps=int(np.asarray(info.get('critic_inner_steps',1)))
        self._count(b,value=inner_steps,critic=inner_steps)
        return self, {k: float(np.asarray(v).mean()) for k,v in info.items()}

    def sample_actions(self, observations, seed=None, temperature=0., **kwargs):
        rng=self.native.rng if seed is None else jax.random.PRNGKey(seed)
        rng, actions=native.sample_actions(rng,self.native.actor.apply_fn,self.native.actor.params,
                                           observations_array(observations),temperature)
        if seed is None: self.native.rng=rng
        return np.clip(np.asarray(actions),-1,1)

    def inference_cost(self, **kwargs): return dict(candidate_count=1, actor_calls=1, nfe=1, critic_evaluations=0)
