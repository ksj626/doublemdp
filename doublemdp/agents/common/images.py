"""Explicit trainable CNN ports of RQL and BDPO; original losses stay intact.

Image packing preserves raw uint8 pixels and optional legitimate proprioception.
Encoders live inside each online/target network and follow native optimization.
"""
from __future__ import annotations
import copy,types
import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from doublemdp.agents.simple._image import ImageEncoder,with_encoder
from doublemdp.agents.simple._observations import observation_spec,blank_observations
from doublemdp.agents.flow.image_port import pack_image
from doublemdp.agents.diffusion.bdpo.agent import BDPOAgent


class PrefixEncodedNetwork(nn.Module):
    """RQL concatenates observations, latent action and time before the network."""
    base: nn.Module
    shape: tuple
    state_dim: int
    features: int=64
    channels: tuple=(16,32,32)
    @nn.compact
    def __call__(self,inputs,*args,**kwargs):
        size=int(np.prod(self.shape))+self.state_dim
        encoded=ImageEncoder(self.shape,self.state_dim,self.features,self.channels)(inputs[...,:size])
        return self.base(jnp.concatenate([encoded,inputs[...,size:]],axis=-1),*args,**kwargs)


class ConditionEncodedNetwork(nn.Module):
    """BDPO DDPM takes the observation as its third positional argument."""
    base: nn.Module
    shape: tuple
    state_dim: int
    features: int=64
    channels: tuple=(16,32,32)
    @nn.compact
    def __call__(self,x,time,condition=None,training=False):
        encoded=ImageEncoder(self.shape,self.state_dim,self.features,self.channels)(condition)
        return self.base(x,time,encoded,training=training)


def _key(seed):
    if seed is None:raise ValueError('Image-port evaluation requires an explicit independent PRNG key')
    return jax.random.PRNGKey(int(seed)) if isinstance(seed,(int,np.integer)) else seed


def _spec_args(spec):
    return (tuple(spec['pixels']),spec['state_dim'],spec['features'],tuple(spec['channels']))


class RQLImageAgent:
    """Native RQL kernel with per-network visual encoders and complete resume."""
    source_commit='229c956efb4494c2b9bb0bbddbd67b761c93f1cc'
    image_port=True
    batch_kind='rql_sequence'
    method='rql'
    @classmethod
    def native_class(cls):
        from doublemdp.agents.flow.rql.agent import RQLAgent
        return RQLAgent
    def __init__(self,native,spec,action_dim):
        self.native=native;self.observation_spec=spec;self.action_dim=action_dim
    @classmethod
    def create(cls,seed,observations,actions,config):
        from doublemdp.agents.flow.rql.agent import RQLAgent,ModuleDict
        spec=observation_spec(observations)
        if spec is None:raise ValueError('RQL image port requires pixels/state dictionary')
        packed=jnp.asarray(pack_image(observations,spec));actions=jnp.asarray(actions)
        if actions.ndim==1:actions=actions[None];packed=packed[None]
        cfg=copy.deepcopy(dict(config));cfg.update(image_encoder=spec,image_port='new_per_network_cnn',agent_name=cls.method)
        original=RQLAgent.create.__func__
        def modules(networks):
            return ModuleDict({name:PrefixEncodedNetwork(network,*_spec_args(spec)) for name,network in networks.items()})
        create=types.FunctionType(original.__code__,dict(original.__globals__,ModuleDict=modules),original.__name__,original.__defaults__,original.__closure__)
        native=create(cls.native_class(),seed,packed,actions,cfg)
        return cls(native,spec,actions.shape[-1])
    @property
    def config(self):return self.native.config
    @property
    def network(self):return self.native.network
    @property
    def rng(self):return self.native.rng
    @property
    def action_chunk_length(self):return self.config['h']
    @property
    def updates(self):return self.native.network.step-1
    def prepare_batch(self,batch):
        return {k:jnp.asarray(pack_image(v,self.observation_spec) if k=='observations' else v) for k,v in batch.items() if k in ('observations','actions','rewards','masks','terminals')}
    def total_loss(self,batch,grad_params,rng=None):
        return self.native.total_loss(self.prepare_batch(batch),grad_params,rng)
    def update(self,batch):
        native,metrics=self.native.update(self.prepare_batch(batch))
        return type(self)(native,self.observation_spec,self.action_dim),metrics
    def sample_actions(self,observations,seed=None,temperature=0.,**kwargs):
        obs=jnp.asarray(pack_image(observations,self.observation_spec));key=_key(seed)
        if obs.ndim==1:
            actions=self.native.sample_actions(obs,key,temperature)
            return actions[0] if self.action_chunk_length==1 else actions
        keys=jax.random.split(key,len(obs))
        actions=jax.vmap(lambda o,k:self.native.sample_actions(o,k,temperature))(obs,keys)
        return actions[:,0] if self.action_chunk_length==1 else actions
    def sample_trace(self,observations,seed,**kwargs):
        return self.native.sample_trace(jnp.asarray(pack_image(observations,self.observation_spec)),_key(seed),**kwargs)
    def continue_flow(self,observations,latent,start_step,temperature=0.):
        return self.native.continue_flow(jnp.asarray(pack_image(observations,self.observation_spec)),latent,start_step,temperature)
    def reverse_cycle(self,observations,endpoint_actions,duration=1.):
        return self.native.reverse_cycle(jnp.asarray(pack_image(observations,self.observation_spec)),endpoint_actions,duration)
    def state_dict(self):
        return dict(image_port=True,method=self.method,source_commit=self.source_commit,config=dict(self.config),
                    observation_spec=copy.deepcopy(self.observation_spec),action_dim=self.action_dim,
                    updates=int(self.updates),native_state=jax.device_get(self.native.state_dict()))
    @classmethod
    def from_state_dict(cls,state):
        if state.get('method')!=cls.method or state.get('source_commit')!=cls.source_commit:raise ValueError('Image checkpoint method/source mismatch')
        agent=cls.create(0,blank_observations(None,state['observation_spec']),np.zeros((1,state['action_dim']),'f'),state['config'])
        agent.native=agent.native.restore_state_dict(state['native_state'])
        if int(agent.updates)!=state['updates']:raise ValueError('Image checkpoint update counter mismatch')
        return agent
    def restore_state_dict(self,state):return type(self).from_state_dict(state)
    def inference_cost(self,**kwargs):return dict(candidate_count=1,nfe=self.config['flow_steps'],actor_calls=self.config['flow_steps'],critic_evaluations=0,action_chunk_length=self.action_chunk_length)


class BDPOImageAgent(BDPOAgent):
    """Native BDPO phase/EMA logic with separately trained image encoders."""
    source_commit='bae22f4cad3f9ce0a220aceb877b0e979de89808'
    image_port=True
    batch_kind='transition'
    @classmethod
    def create(cls,seed,observations,actions,config=None):
        from types import SimpleNamespace
        from doublemdp.agents.diffusion.bdpo.agent import default_config,DDPMBackbone,Ensemblize
        spec=observation_spec(observations)
        if spec is None:raise ValueError('BDPO image port requires pixels/state dictionary')
        packed=pack_image(observations,spec);actions=np.asarray(actions)
        cfg=copy.deepcopy(config or default_config());cfg.update(image_encoder=spec,image_port='new_per_network_cnn')
        def namespace(value):
            if isinstance(value,dict):return SimpleNamespace(**{k:namespace(v) for k,v in value.items()})
            if isinstance(value,list):return tuple(value)
            return value
        def backbone(**kwargs):return ConditionEncodedNetwork(DDPMBackbone(**kwargs),*_spec_args(spec))
        def ensemble(**kwargs):return with_encoder(Ensemblize(**kwargs),spec)
        original=BDPOAgent.__init__
        initialize=types.FunctionType(original.__code__,dict(original.__globals__,DDPMBackbone=backbone,Ensemblize=ensemble),original.__name__,original.__defaults__,original.__closure__)
        agent=cls.__new__(cls);initialize(agent,packed.shape[-1],actions.shape[-1],namespace(cfg),seed)
        agent.observation_spec=spec;agent.config_dict=cfg
        agent.pretrain_steps=int(cfg.get('pretrain_steps',100000));agent.eval_num_samples=int(cfg.get('eval_num_samples',1))
        if agent.pretrain_steps==0:agent.prepare_training()
        return agent
    def prepare_batch(self,batch):
        return {k:pack_image(v,self.observation_spec) if k in ('observations','next_observations') else v for k,v in batch.items()}
    def update(self,batch):return super().update(self.prepare_batch(batch))
    def sample_actions(self,observations,seed=None,**kwargs):
        return super().sample_actions(pack_image(observations,self.observation_spec),seed=_key(seed),**kwargs)
    def sample_trace(self,observations,seed=0,**kwargs):
        return super().sample_trace(pack_image(observations,self.observation_spec),seed=_key(seed),**kwargs)
    def continue_from_latent(self,observations,latent,native_time,seed=0,return_info=False):
        return super().continue_from_latent(pack_image(observations,self.observation_spec),latent,native_time,_key(seed),return_info)
    def state_dict(self):
        state=super().state_dict();state.update(image_port=True,method='bdpo',source_commit=self.source_commit,observation_spec=copy.deepcopy(self.observation_spec));return state
    @classmethod
    def from_state_dict(cls,state):
        if state.get('method')!='bdpo' or state.get('source_commit')!=cls.source_commit:raise ValueError('Image checkpoint method/source mismatch')
        agent=cls.create(0,blank_observations(None,state['observation_spec']),np.zeros((1,state['act_dim']),'f'),state['config'])
        for name,value in state['models'].items():setattr(agent,name,flax.serialization.from_state_dict(getattr(agent,name),value))
        agent.rng=jnp.asarray(state['rng']);agent._is_pretraining=state['pretraining'];agent._n_pretraining_steps=state['pretrain_counter'];agent._n_training_steps=state['train_counter']
        if agent.target_learning['mode'] not in ('native', 'functional_regularized'):
            agent.q0_target, agent.vt_target = agent.q0, agent.vt
        return agent
    def inference_cost(self,**kwargs):
        n=1 if self._is_pretraining else self.eval_num_samples
        return dict(candidate_count=n,nfe=n*self.cfg.diffusion.steps,actor_calls=self.cfg.diffusion.steps,critic_evaluations=0 if self._is_pretraining or self.cfg.temperature is None else n,action_chunk_length=1)


def image_agent_class(method):
    if method == 'adjointer':
        from doublemdp.agents.flow.adjointer.images import AdjointerImageAgent
        return AdjointerImageAgent
    return {'rql':RQLImageAgent,'bdpo':BDPOImageAgent}[method]
