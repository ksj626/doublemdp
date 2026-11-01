"""Author DAC, soft diffusion-noise Q guidance; fixed/dual eta explicit."""
import inspect
import jax
import numpy as np
from ._dac import learner as native
from ..simple._adapter import JaxAdapter,numeric_batch,observations_array


def default_config(task='halfcheetah-medium-v2'):
    cfg={k:v.default for k,v in inspect.signature(native.DACLearner).parameters.items()
         if v.default is not inspect.Parameter.empty}
    cfg.pop("encoder_spec",None)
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

    def update(self,batch):
        b=numeric_batch(batch);info=self.native.update(native.Batch(**b));self._count(b)
        return self,{k:float(np.asarray(v).mean()) for k,v in info.items()}

    def sample_actions(self,observations,seed=None,num_samples=None,**kwargs):
        old_rng=self.native.rng;old_n=self.native.num_action_samples
        if seed is not None:self.native.rng=jax.random.PRNGKey(seed)
        if num_samples is not None:self.native.num_action_samples=int(num_samples)
        try:return np.asarray(self.native.sample_actions(observations_array(observations),batch_act=True))
        finally:
            if seed is not None:self.native.rng=old_rng
            self.native.num_action_samples=old_n

    def inference_cost(self,num_samples=None,**kwargs):
        n=num_samples or self.config['num_action_samples'];t=self.config['T'] if self.config['sampler']=='ddpm' else self.config['ddim_step']
        return dict(candidate_count=n,actor_calls=t+self.config['num_last_repeats'],nfe=n*(t+self.config['num_last_repeats']),critic_evaluations=n*self.config['num_qs'])
