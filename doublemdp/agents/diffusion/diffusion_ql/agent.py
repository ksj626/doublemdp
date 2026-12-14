"""Native PyTorch Diffusion-QL with private resumable RNG and numeric batches."""
from contextlib import contextmanager
from copy import deepcopy
import numpy as np
import torch
from doublemdp.agents.diffusion.diffusion_ql.core.ql_diffusion import Diffusion_QL
from doublemdp.agents.simple._observations import pack_observations,observation_spec,blank_observations
from doublemdp.agents.diffusion.diffusion_ql.images import EncodedDenoiser,EncodedCritic


def default_config():
    return dict(max_action=1.,device='cpu',discount=.99,tau=.005,max_q_backup=False,eta=1.,
      beta_schedule='vp',n_timesteps=5,ema_decay=.995,step_start_ema=1000,update_ema_every=5,
      lr=3e-4,lr_decay=False,lr_maxt=2000,grad_norm=9.,scheduler_interval=50000,candidate_count=50)


class FixedBatch:
    def __init__(self,batch,device):
        self.batch=tuple(torch.as_tensor(np.array(pack_observations(batch[k]) if k in ('observations','next_observations') else batch[k],copy=True),dtype=torch.float32,device=device)
                         for k in ('observations','actions','next_observations','rewards','masks'))
        self.batch=(*self.batch[:3],self.batch[3].reshape(-1,1),self.batch[4].reshape(-1,1))
    def sample(self,n):return self.batch


class DiffusionQLAgent:
    @classmethod
    def create(cls,seed,observations,actions,config=None):
        cfg=default_config();cfg.update(config or {})
        cfg.pop('image_encoder',None)
        spec=observation_spec(observations)
        obj=cls();obj.config=deepcopy(cfg);obj.observation_spec=spec;obj.observation_shape=pack_observations(observations).shape[1:];obj.action_shape=np.shape(actions)[1:]
        obj.counters=dict(updates=0,actor_updates=0,critic_updates=0,value_updates=0,sampled_transitions=0,training_environment_interactions=0)
        obj.rng_numpy=np.random.RandomState(seed).get_state()
        devices=[] if cfg['device']=='cpu' else [torch.device(cfg['device']).index or 0]
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            kwargs={k:v for k,v in cfg.items() if k not in ('scheduler_interval','candidate_count')}
            state_dim=obj.observation_shape[-1] if spec is None else spec['features']+spec['state_dim']
            obj.native=Diffusion_QL(state_dim,obj.action_shape[-1],**kwargs)
            if spec is not None:
                obj.config['image_encoder']=deepcopy(spec)
                obj.native.actor.model=EncodedDenoiser(obj.native.actor.model,spec).to(cfg['device'])
                obj.native.model=obj.native.actor.model
                obj.native.ema_model=deepcopy(obj.native.actor)
                obj.native.critic=EncodedCritic(obj.native.critic,spec).to(cfg['device'])
                obj.native.critic_target=deepcopy(obj.native.critic)
                obj.native.actor_optimizer=torch.optim.Adam(obj.native.actor.parameters(),lr=cfg['lr'])
                obj.native.critic_optimizer=torch.optim.Adam(obj.native.critic.parameters(),lr=3e-4)
                if cfg['lr_decay']:
                    obj.native.actor_lr_scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(obj.native.actor_optimizer,T_max=cfg['lr_maxt'],eta_min=0.)
                    obj.native.critic_lr_scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(obj.native.critic_optimizer,T_max=cfg['lr_maxt'],eta_min=0.)
            from .targets import configure
            configure(obj.native)
            obj.rng_torch=torch.get_rng_state().clone()
            obj.rng_cuda={d:torch.cuda.get_rng_state(d).clone() for d in devices}
        return obj

    @contextmanager
    def _rng(self,seed=None):
        old_numpy=np.random.get_state();devices=list(self.rng_cuda)
        try:
            with torch.random.fork_rng(devices=devices):
                if seed is None:
                    np.random.set_state(self.rng_numpy);torch.set_rng_state(self.rng_torch)
                    for d,rng in self.rng_cuda.items():torch.cuda.set_rng_state(rng,d)
                else:
                    np.random.seed(seed);torch.manual_seed(seed)
                yield
                if seed is None:
                    self.rng_numpy=np.random.get_state();self.rng_torch=torch.get_rng_state().clone()
                    self.rng_cuda={d:torch.cuda.get_rng_state(d).clone() for d in devices}
        finally:np.random.set_state(old_numpy)

    def update(self,batch):
        b=FixedBatch(batch,self.config['device'])
        with self._rng():
            # Upstream advances cosine schedules once per train() call (50k updates in main),
            # not per optimizer update. Preserve that cadence with the numeric-batch interface.
            decay=self.native.lr_decay;self.native.lr_decay=False
            try:info=self.native.train(b,1,len(batch['actions']))
            finally:self.native.lr_decay=decay
            if decay and self.native.step%self.config['scheduler_interval']==0:
                self.native.actor_lr_scheduler.step();self.native.critic_lr_scheduler.step()
        self.counters['updates']+=1;self.counters['actor_updates']+=1;self.counters['critic_updates']+=int(info.get('target_learning/critic_steps', [1])[0])
        self.counters['sampled_transitions']+=len(batch['actions'])
        return self,{k:float(v[0]) for k,v in info.items()}

    def sample_actions(self,observations,seed=None,num_samples=None,**kwargs):
        observations=pack_observations(observations)
        n=num_samples or self.config['candidate_count'];outputs=[]
        with self._rng(seed),torch.no_grad():
            for observation in observations:
                states=torch.as_tensor(observation,device=self.config['device']).reshape(1,-1).repeat(n,1)
                actions=self.native.actor.sample(states)
                q=self.native.policy_critic.q_min(states,actions).flatten()
                idx=torch.multinomial(torch.softmax(q,dim=0),1)
                outputs.append(actions[idx].cpu().numpy().reshape(self.action_shape))
        return np.stack(outputs)

    def sample_trace(self,observations,seed=0,num_samples=None):
        """Use the author's retained diffusion loop and actual categorical selection."""
        n=int(num_samples or self.config['candidate_count']);paths=[];candidates=[];indices=[];scores=[]
        # With an explicit seed the private RNG context is read-only. For None,
        # restore private states after tracing as well.
        saved_numpy=deepcopy(self.rng_numpy);saved_torch=self.rng_torch.clone();saved_cuda=deepcopy(self.rng_cuda)
        try:
            with self._rng(seed),torch.no_grad():
                for observation in pack_observations(observations):
                    states=torch.as_tensor(observation,device=self.config['device']).reshape(1,-1).repeat(n,1)
                    actions,chain=self.native.actor.p_sample_loop(states,(n,*self.action_shape),return_diffusion=True)
                    actions=actions.clamp_(-self.config['max_action'],self.config['max_action'])
                    q=self.native.policy_critic.q_min(states,actions).flatten();idx=torch.multinomial(torch.softmax(q,dim=0),1)
                    paths.append(chain.cpu().numpy());candidates.append(actions.cpu().numpy());scores.append(q.cpu().numpy());indices.append(int(idx.item()))
        finally:self.rng_numpy=saved_numpy;self.rng_torch=saved_torch;self.rng_cuda=saved_cuda
        paths=np.stack(paths);actions=np.stack(candidates);indices=np.asarray(indices);rows=np.arange(len(indices))
        return dict(actions=actions[rows,indices],trace=paths[rows,indices],candidate_traces=paths,candidate_actions=actions,
          candidate_indices=indices,candidate_scores=np.stack(scores),native_candidate_count=n,native_times=np.arange(self.config['n_timesteps'],-1,-1),
          metadata=dict(sampler='source posterior DDPM',selection='categorical softmax policy minQ over currentactor candidates',clip='predicted clean action each reverse step and final action; intermediate noisy states unbounded',objective='diffusion BC plus differentiated Q objective; no native inner value or KL identity'))

    def inference_cost(self,num_samples=None,**kwargs):
        n=num_samples or self.config['candidate_count'];t=self.config['n_timesteps']
        return dict(candidate_count=n,actor_calls=t,nfe=n*t,critic_evaluations=2*n)

    def state_dict(self):
        def cpu(x):
            if isinstance(x,torch.Tensor):return x.detach().cpu().clone()
            if isinstance(x,dict):return {k:cpu(v) for k,v in x.items()}
            if isinstance(x,list):return [cpu(v) for v in x]
            if isinstance(x,tuple):return tuple(cpu(v) for v in x)
            return deepcopy(x)
        names=['actor','ema_model','critic','critic_target','actor_optimizer','critic_optimizer']
        if self.config['lr_decay']:names+=['actor_lr_scheduler','critic_lr_scheduler']
        return dict(version=1,config=deepcopy(self.config),observation_shape=self.observation_shape,
          action_shape=self.action_shape,observation_spec=self.observation_spec,counters=deepcopy(self.counters),step=self.native.step,
          states={n:cpu(getattr(self.native,n).state_dict()) for n in names},
          rng_numpy=deepcopy(self.rng_numpy),rng_torch=self.rng_torch.clone(),rng_cuda=cpu(self.rng_cuda))

    @classmethod
    def from_state_dict(cls,state):
        obj=cls.create(0,blank_observations(state['observation_shape'],state.get('observation_spec')),np.zeros((1,*state['action_shape']),np.float32),state['config'])
        for n,s in state['states'].items():getattr(obj.native,n).load_state_dict(s)
        obj.native.step=state['step'];obj.counters=deepcopy(state['counters'])
        obj.rng_numpy=state['rng_numpy'];obj.rng_torch=state['rng_torch'].clone();obj.rng_cuda=deepcopy(state['rng_cuda'])
        return obj

    def __getstate__(self):return self.state_dict()
    def __setstate__(self,state):self.__dict__.update(type(self).from_state_dict(state).__dict__)
