"""Offline current-export IDQL simple learner (7582571 bug-fix revision)."""
import jax
import numpy as np
from .idql_kernels import IDQLState
from ..simple._adapter import JaxAdapter,numeric_batch,observations_array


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
        obj.native=IDQLState.create(seed,ArraySpace(observations_array(observations)[0]),ArraySpace(np.asarray(actions)[0]),encoder_spec=obj.observation_spec,**cfg)
        return obj

    def update(self,batch):
        b=numeric_batch(batch);self.native,info=self.native.update(b);self._count(b,value=1)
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

    def inference_cost(self,num_samples=None,**kwargs):
        n=num_samples or self.config['N'];t=self.config['T']+self.config['M']
        return dict(candidate_count=n,actor_calls=t,nfe=n*t,critic_evaluations=n*self.config['num_qs'])
