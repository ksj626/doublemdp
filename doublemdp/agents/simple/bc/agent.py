"""Explicit Gaussian maximum-likelihood BC using original IQL's actor class.

Global learned diagonal log standard deviation, tanh mean (unsquashed Gaussian),
action-dimension-summed log likelihood, deterministic clipped mean evaluation.
"""
import jax
import jax.numpy as jnp
import numpy as np
import optax
from doublemdp.agents.simple.iql import native
from doublemdp.agents.simple._image import with_encoder
from doublemdp.agents.simple._adapter import JaxAdapter, numeric_batch, observations_array


def default_config():
    return dict(actor_lr=3e-4, hidden_dims=[256,256], dropout_rate=None, max_steps=1000000,
                opt_decay_schedule='cosine')


@jax.jit
def bc_update(rng, actor, observations, actions):
    rng,key=jax.random.split(rng)
    def loss(params):
        dist=actor.apply({'params':params},observations,training=True,rngs={'dropout':key})
        nll=-dist.log_prob(actions).mean()
        return nll, {'actor_loss':nll}
    actor,info=actor.apply_gradient(loss)
    return rng,actor,info


class BCAgent(JaxAdapter):
    model_names=('actor',)
    @classmethod
    def create(cls, seed, observations, actions, config=None):
        cfg=default_config();cfg.update(config or {});cfg['hidden_dims']=tuple(cfg['hidden_dims'])
        cfg.pop("image_encoder",None)
        obj=cls();obj._init_adapter(cfg,observations,actions)
        obj.rng,key=jax.random.split(jax.random.PRNGKey(seed))
        net=native.NormalTanhPolicy(cfg['hidden_dims'],np.shape(actions)[-1],
            log_std_scale=1e-3,log_std_min=-5.,dropout_rate=cfg['dropout_rate'],
            state_dependent_std=False,tanh_squash_distribution=False)
        tx=(optax.chain(optax.scale_by_adam(),optax.scale_by_schedule(optax.cosine_decay_schedule(-cfg['actor_lr'],cfg['max_steps'])))
            if cfg['opt_decay_schedule']=='cosine' else optax.adam(cfg['actor_lr']))
        net=with_encoder(net,obj.observation_spec)
        obj.actor=native.Model.create(net,[key,observations_array(observations)[:1]],tx)
        return obj

    def update(self,batch):
        # Only BC observations/actions are read; no reward oracle is accepted.
        obs=observations_array(batch['observations']); actions=jnp.asarray(batch['actions'],jnp.float32)
        self.rng,self.actor,info=bc_update(self.rng,self.actor,obs,actions)
        self._count(batch,critic=0)
        return self,{k:float(v) for k,v in info.items()}

    def sample_actions(self,observations,seed=None,temperature=0.,**kwargs):
        rng=self.rng if seed is None else jax.random.PRNGKey(seed)
        rng,actions=native.sample_actions(rng,self.actor.apply_fn,self.actor.params,observations_array(observations),temperature)
        if seed is None:self.rng=rng
        return np.clip(np.asarray(actions),-1,1)

    def inference_cost(self,**kwargs):return dict(candidate_count=1,actor_calls=1,nfe=1,critic_evaluations=0)
