"""Offline current-export IDQL simple learner (7582571 bug-fix revision)."""
import jax
import jax.numpy as jnp
import numpy as np
from doublemdp.agents.diffusion.idql.kernels import IDQLState
from doublemdp.agents.simple._adapter import JaxAdapter,numeric_batch,observations_array
from doublemdp.agents.common.target_learning import options, enabled


class ArraySpace:
    """Creation-only shape/sample adapter; no environment is constructed."""
    def __init__(self,value):self.value=np.asarray(value);self.shape=self.value.shape
    def sample(self):return self.value


def default_config(task='halfcheetah-medium-v2'):
    cfg=dict(actor_lr=3e-4,critic_lr=3e-4,value_lr=3e-4,critic_hidden_dims=[256,256],
      discount=.99,tau=.005,critic_hyperparam=.9 if 'antmaze' in task else .7,
      ddpm_temperature=1.,num_qs=2,actor_num_blocks=3,actor_tau=.001,
      actor_dropout_rate=.1,actor_layer_norm=True,value_layer_norm=True,policy_temperature=3.,
      T=5,time_dim=128,N=64,M=0,clip_sampler=True,beta_schedule='vp',decay_steps=3000000)
    return cfg


class IDQLAgent(JaxAdapter):
    model_names=('score_model','target_score_model','critic','target_critic','value')
    @classmethod
    def create(cls,seed,observations,actions,config=None):
        cfg=default_config();cfg.update(config or {});cfg['critic_hidden_dims']=tuple(cfg['critic_hidden_dims'])
        cfg.pop("image_encoder",None)
        obj=cls();obj._init_adapter(cfg,observations,actions)
        native_config={k:v for k,v in cfg.items() if k not in ('training_schedule','paper_actor_batch_size','paper_critic_batch_size','target_learning')}
        if cfg.get('training_schedule','current_joint') not in ('current_joint','paper_separate_2_to_1'):raise ValueError('Unknown IDQL training schedule')
        obj.native=IDQLState.create(seed,ArraySpace(observations_array(observations)[0]),ArraySpace(np.asarray(actions)[0]),encoder_spec=obj.observation_spec,**native_config)
        if enabled(cfg):
            from doublemdp.agents.simple.target_variants import convert_model
            obs=observations_array(observations)[:1];act=jnp.asarray(actions)[:1]
            keys=jax.random.split(jax.random.fold_in(jax.random.PRNGKey(seed),775),2)
            updates={}
            for name,inputs,heads,key in (('critic',(obs,act),cfg['num_qs'],keys[0]),('value',(obs,),1,keys[1])):
                model=getattr(obj.native,name)
                updates[name]=convert_model(model.apply_fn.__self__,model.params,model.tx,obj.config,key,inputs,cfg['critic_hidden_dims'],heads)
            updates['target_critic']=updates['critic']
            obj.native=obj.native.replace(**updates)
        return obj

    def _update_values(self,batch):
        if not enabled(self.config):
            self.native,info=self.native.update_iql(batch)
            return info
        from doublemdp.agents.simple.target_variants import update_iql_values
        from doublemdp.agents.diffusion.idql.kernels import sample_diffusion
        cfg=self.config;target_cfg=options(cfg)
        if target_cfg['mode']=='crossq':
            next_actions,_=sample_diffusion(self.native.score_model.apply_fn,self.native.target_score_model.params,
                jax.random.fold_in(self.native.rng,776),batch['next_observations'],self.native.alphas,
                self.native.alpha_hats,self.native.betas,cfg['ddpm_temperature'],steps=cfg['T'],
                action_dim=self.native.action_dim,repeats=cfg['M'],clip=cfg['clip_sampler'])
        else:next_actions=batch['actions']
        target_cfg.update(expectile=cfg['critic_hyperparam'],discount=cfg['discount'])
        critic,value,info=update_iql_values(self.native.critic,self.native.value,batch,next_actions,
            config=tuple(sorted(target_cfg.items())),outer_step=self.counters['value_updates'])
        self.native=self.native.replace(critic=critic,value=value,target_critic=critic)
        return info

    def batch_requirements(self):
        if self.config.get('training_schedule')!='paper_separate_2_to_1':return None
        return dict(actor=int(self.config.get('paper_actor_batch_size',1024)),critic=int(self.config.get('paper_critic_batch_size',256)) if (self.counters['updates']+1)%2==0 else 0)

    def update(self,batch):
        requirements=self.batch_requirements()
        if requirements is not None:
            if 'actor' not in batch:raise ValueError('Paper IDQL requires separately sampled actor and critic batches')
            actor=numeric_batch(batch['actor'])
            if len(actor['actions'])!=requirements['actor']:raise ValueError('Wrong paper actor batch size')
            critic=numeric_batch(batch['critic']) if requirements['critic'] else None
            if critic is not None and len(critic['actions'])!=requirements['critic']:raise ValueError('Wrong paper critic batch size')
            if not requirements['critic'] and batch.get('critic') is not None:raise ValueError('Unexpected critic batch on actor-only iteration')
            self.native,info=self.native.update_actor(actor)
            if critic is not None:
                info.update(self._update_values(critic))
            count=int(np.asarray(info.get('critic_inner_steps',int(critic is not None))))
            self._count(actor,critic=count,value=count)
            self.counters['sampled_transitions']+=len(critic['actions']) if critic is not None else 0
            return self,{k:float(np.asarray(v).mean()) for k,v in info.items()}
        b=numeric_batch(batch)
        if enabled(self.config):
            self.native,info=self.native.update_actor(b)
            info.update(self._update_values(b))
        else:self.native,info=self.native.update(b)
        count=int(np.asarray(info.get('critic_inner_steps',1)))
        self._count(b,value=count,critic=count)
        return self,{k:float(np.asarray(v).mean()) for k,v in info.items()}

    def sample_actions(self,observations,seed=None,num_samples=None,**kwargs):
        # Loop independent environment states through exact source single-state sampler.
        obj=self.native
        if seed is not None:obj=obj.replace(rng=jax.random.PRNGKey(seed))
        if num_samples is not None:obj=obj.replace(N=int(num_samples))
        actions=[]
        for obs in observations_array(observations):
            action,obj=obj.eval_actions(obs);actions.append(np.asarray(action).reshape(self.action_shape))
        if seed is None:self.native=self.native.replace(rng=obj.rng)
        return np.stack(actions)

    def sample_trace(self,observations,seed=0,num_samples=None):
        """Retain all native target-behavior candidates and their greedy selection."""
        import jax.numpy as jnp
        from doublemdp.agents.diffusion.idql.trace import sample_diffusion_trace
        obj=self.native;n=int(num_samples or obj.N);cfg=dict(obj.config)
        rng=obj.rng if seed is None else jax.random.PRNGKey(seed);paths=[];candidates=[];scores=[];indices=[]
        for observation in observations_array(observations):
            obs=jnp.repeat(observation[None],n,axis=0)
            actions,rng,chain=sample_diffusion_trace(obj.score_model.apply_fn,obj.target_score_model.params,rng,obs,obj.alphas,obj.alpha_hats,obj.betas,cfg['ddpm_temperature'],steps=cfg['T'],action_dim=obj.action_dim,repeats=cfg['M'],clip=cfg['clip_sampler'])
            rng,_=jax.random.split(rng)
            q=(obj.target_critic.predict(obs,actions) if hasattr(obj.target_critic,'predict') else obj.target_critic.apply_fn({'params':obj.target_critic.params},obs,actions)).min(0)
            paths.append(np.asarray(chain));candidates.append(np.asarray(actions));scores.append(np.asarray(q));indices.append(int(jnp.argmax(q)))
        paths=np.stack(paths);actions=np.stack(candidates);indices=np.asarray(indices);rows=np.arange(len(indices))
        return dict(actions=actions[rows,indices],trace=paths[rows,indices],candidate_traces=paths,candidate_actions=actions,
          candidate_indices=indices,candidate_scores=np.stack(scores),native_candidate_count=n,native_times=np.r_[np.arange(cfg['T'],-1,-1),np.zeros(cfg['M'],dtype=int)],
          metadata=dict(sampler='source VP DDPM',selection='target minQ greedy over target-behavior candidates',clip='each reverse state and final action' if cfg['clip_sampler'] else 'final action only',objective='behavior denoising with separate IQL value/critic; no native inner value or KL identity'))

    def inference_cost(self,num_samples=None,**kwargs):
        n=num_samples or self.config['N'];t=self.config['T']+self.config['M']
        return dict(candidate_count=n,actor_calls=t,nfe=n*t,critic_evaluations=n*self.config['num_qs'])
