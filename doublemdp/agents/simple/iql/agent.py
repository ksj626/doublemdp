"""Original author IQL (09d7002), distinct from the FQL benchmark port."""
import jax
import numpy as np
from doublemdp.agents.simple.iql import native
from doublemdp.agents.simple._adapter import JaxAdapter, numeric_batch, observations_array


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
        obj.native=native.Learner(seed, observations_array(observations)[:1], np.asarray(actions)[:1], encoder_spec=obj.observation_spec, **cfg)
        return obj

    def update(self, batch):
        b=numeric_batch(batch); info=self.native.update(native.Batch(**b)); self._count(b,value=1)
        return self, {k: float(np.asarray(v).mean()) for k,v in info.items()}

    def sample_actions(self, observations, seed=None, temperature=0., **kwargs):
        rng=self.native.rng if seed is None else jax.random.PRNGKey(seed)
        rng, actions=native.sample_actions(rng,self.native.actor.apply_fn,self.native.actor.params,
                                           observations_array(observations),temperature)
        if seed is None: self.native.rng=rng
        return np.clip(np.asarray(actions),-1,1)

    def inference_cost(self, **kwargs): return dict(candidate_count=1, actor_calls=1, nfe=1, critic_evaluations=0)
