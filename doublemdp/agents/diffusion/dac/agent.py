"""Author DAC, soft diffusion-noise Q guidance; fixed/dual eta explicit."""
import inspect
import jax
import numpy as np
from doublemdp.agents.diffusion.dac.core import learner as native
from doublemdp.agents.simple._adapter import JaxAdapter,numeric_batch,observations_array


def default_config(task='halfcheetah-medium-v2'):
    cfg={k:v.default for k,v in inspect.signature(native.DACLearner).parameters.items()
         if v.default is not inspect.Parameter.empty}
    cfg.pop("encoder_spec",None)
    cfg.pop("target_learning",None)
    cfg.update(hidden_dims=[256,256,256],num_qs=10,eta=1.,eta_lr=.001,bc_threshold=1.,rho=0.)
    if 'walker' in task:cfg['rho']=1.
    if 'hopper' in task:cfg['rho']=1.5
    if 'medium-expert' in task and 'halfcheetah' in task:cfg['bc_threshold']=.1
    if 'medium-expert' in task and 'hopper' in task:cfg['bc_threshold']=.05
    if 'antmaze' in task:
        cfg.update(eta=.1,eta_lr=0.,rho=1.,maxQ=True)
        if 'large' in task:cfg['critic_lr']=.001
        if 'large-play' in task:cfg['rho']=1.1
    return cfg


class DACAgent(JaxAdapter):
    model_names=('actor','actor_tar','critic','critic_tar')
    scalar_names=('rng','eta','_n_training_steps')
    @classmethod
    def create(cls,seed,observations,actions,config=None):
        cfg=default_config();cfg.update(config or {});cfg['hidden_dims']=tuple(cfg['hidden_dims'])
        if cfg['actor_path'] is not None:raise ValueError('Restore full state_dict; weights-only actor paths are not resumable runs.')
        if cfg['sampler']=='ddpm_qg' or cfg['act_with_q_guid']:
            raise ValueError('Separate optional inference Q-guidance source has cached bound-method state/signature hazards; canonical DAC uses ddpm/ddim.')
        cfg.pop("image_encoder",None)
        cfg.pop("encoder_spec",None)
        obj=cls();obj._init_adapter(cfg,observations,actions)
        obj.native=native.DACLearner(observations_array(observations)[:1],np.asarray(actions)[:1],seed,encoder_spec=obj.observation_spec,**cfg)
        return obj

    @classmethod
    def from_state_dict(cls, state):
        obj = super().from_state_dict(state)
        if obj.native.target_learning['mode'] not in ('native', 'functional_regularized'):
            obj.native.critic_tar = obj.native.critic
        return obj

    def update(self,batch):
        b=numeric_batch(batch);info=self.native.update(native.Batch(**b));self._count(b, critic=int(info.get('target_learning/critic_steps', 1)))
        return self,{k:float(np.asarray(v).mean()) for k,v in info.items()}

    def sample_actions(self,observations,seed=None,num_samples=None,**kwargs):
        old_rng=self.native.rng;old_n=self.native.num_action_samples
        if seed is not None:self.native.rng=jax.random.PRNGKey(seed)
        if num_samples is not None:self.native.num_action_samples=int(num_samples)
        try:return np.asarray(self.native.sample_actions(observations_array(observations),batch_act=True))
        finally:
            if seed is not None:self.native.rng=old_rng
            self.native.num_action_samples=old_n

    def sample_trace(self,observations,seed=0,num_samples=None):
        """Actual native candidate chains and selected chain, without state mutation."""
        import jax.numpy as jnp
        from doublemdp.agents.diffusion.dac.core.trace import ddpm_trace,ddim_trace
        model=self.native;n=int(num_samples or model.num_action_samples)
        obs=observations_array(observations);batch=len(obs);repeated=jnp.repeat(obs,n,axis=0)
        rng=model.rng if seed is None else jax.random.PRNGKey(seed);rng,key=jax.random.split(rng)
        if model.action_prior=='normal':prior=jax.random.normal(key,(len(repeated),model.act_dim))
        elif model.action_prior=='zeros':prior=jnp.zeros((len(repeated),model.act_dim))
        elif callable(model.action_prior):prior=model.action_prior(key,(len(repeated),model.act_dim))
        else:raise ValueError(model.action_prior)
        args=(rng,model.actor.apply,model.actor.params,model.T,repeated,model.alphas,model.alpha_hats,1.,model.num_last_repeats,model.clip_sampler,prior)
        if model.sampler=='ddpm':actions,rng,paths=ddpm_trace(*args);times=np.arange(model.T,-1,-1)
        elif model.sampler=='ddim':
            actions,rng,paths=ddim_trace(*args,model.ddim_step);times=np.r_[np.arange(model.T,0,-(model.T//model.ddim_step)),0]
        else:raise ValueError('Trace requires the audited DDPM/DDIM deployment')
        rng,key=jax.random.split(rng);qs=model.policy_critic.apply(model.policy_critic.params,repeated,actions).mean(0).reshape(batch,n)
        if model.temperature<=0:indices=jnp.argmax(qs,axis=-1)
        else:indices=jax.random.categorical(key,logits=(qs/(jnp.abs(qs)+1e-6))/(1e-6+model.temperature),axis=-1)
        paths=np.asarray(paths).reshape(batch,n,paths.shape[1],model.act_dim);actions=np.asarray(actions).reshape(batch,n,model.act_dim);indices=np.asarray(indices)
        return dict(actions=actions[np.arange(batch),indices],trace=paths[np.arange(batch),indices],candidate_traces=paths,
          candidate_actions=actions,candidate_indices=indices,candidate_scores=np.asarray(qs),native_candidate_count=n,
          native_times=np.r_[times,np.zeros(model.num_last_repeats,dtype=int)],metadata=dict(sampler=model.sampler,selection='policy ensemble meanQ argmax or source normalized-softmax',clip='DDPM predicted-clean-action clipping; DDIM current-state clipping' if model.clip_sampler else 'none',objective='native DAC soft noise-space Q guidance; trace is descriptive, no selected-chain KL identity'))

    def inference_cost(self,num_samples=None,**kwargs):
        n=num_samples or self.config['num_action_samples'];t=self.config['T'] if self.config['sampler']=='ddpm' else self.config['ddim_step']
        return dict(candidate_count=n,actor_calls=t+self.config['num_last_repeats'],nfe=n*(t+self.config['num_last_repeats']),critic_evaluations=n*self.config['num_qs'])
