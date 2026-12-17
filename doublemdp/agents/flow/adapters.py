"""Thin strict-offline adapters around pinned native JAX agent kernels.

Native mode preserves the published optimization and deployment policy.
QAM-family native flattened chunks are exposed as (..., H, A) when H > 1.
"""
from __future__ import annotations
import copy
import importlib
from typing import Any, ClassVar

import flax
import jax
import jax.numpy as jnp
import numpy as np


SOURCES = {
    'mvp': ('doublemdp.agents.flow.mvp.native', 'MVPAgent', '54289ec32f3b0c59cb5b719b8e08382bc242267e'),
    'ce_dmd': ('doublemdp.agents.flow.ce_dmd.native', 'CEDMDAgent', 'custom_clean_q_energy_dmd_v1'),
    'e_dmd': ('doublemdp.agents.flow.e_dmd.native', 'EDMDAgent', 'custom_energy_ratio_dmd_v1'),
    'direct_dmd': ('doublemdp.agents.flow.direct_dmd.native', 'DirectDMDAgent', 'custom_direct_bellman_dmd_v1'),
    'fm_dmd': ('doublemdp.agents.flow.fm_dmd.native', 'FMDMDAgent', 'custom_flow_map_value_dmd_v1'),
    'local_dmd': ('doublemdp.agents.flow.local_dmd.native', 'LocalDMDAgent', 'custom_local_qflow_dmd_v1'),
    'paired_dmd': ('doublemdp.agents.flow.paired_dmd.native', 'PairedDMDAgent', 'custom_paired_bootstrap_dmd_v1'),
    'direct_qflow_dmd': ('doublemdp.agents.flow.direct_qflow_dmd.native', 'DirectQFlowDMDAgent', 'custom_direct_qflow_dmd_v1'),
    'fake_dmd': ('doublemdp.agents.flow.fake_dmd.native', 'FakeDMDAgent', 'custom_fake_flow_corrected_dmd_v1'),
    'shourcut': ('doublemdp.agents.flow.shourcut.native', 'ShourcutAgent', 'custom_shourcut_inner_value_v1'),
    'fin': ('doublemdp.agents.flow.fin.native', 'FINAgent', 'custom_fbrac_reverse_inner_td_v2'),
    'fbrac': ('doublemdp.agents.flow.fbrac.native', 'FBRACAgent', '2726d767c9a0a7a46d49693f0391f73dc2cf58ac'),
    'fql': ('doublemdp.agents.flow.fql.native', 'FQLAgent', 'e8cd16eb490332924dfa2492097219f181765933'),
    'ifql': ('doublemdp.agents.flow.ifql.native', 'IFQLAgent', 'e8cd16eb490332924dfa2492097219f181765933'),
    'qam': ('doublemdp.agents.flow.qam.native', 'QAMAgent', '2726d767c9a0a7a46d49693f0391f73dc2cf58ac'),
    'qsm_offline_port': ('doublemdp.agents.diffusion.qsm_offline_port.native', 'DCGQLAgent', '2726d767c9a0a7a46d49693f0391f73dc2cf58ac'),
    'qflow': ('doublemdp.agents.flow.qflow.native', 'QFlowAgent', '8b4517827a66400db41b938ac3f7316e30ec4011'),
    'qflow_advanced': ('doublemdp.agents.flow.qflow.advanced', 'QFlowAgent', '8b4517827a66400db41b938ac3f7316e30ec4011'),
}


def frozen_values(value):
    if isinstance(value, dict):
        return {k:frozen_values(v) for k,v in value.items()}
    if isinstance(value, (tuple,list)):
        return tuple(frozen_values(v) for v in value)
    return value


class FlowAdapter(flax.struct.PyTreeNode):
    native: Any
    observation_shape: tuple = flax.struct.field(pytree_node=False)
    action_dim: int = flax.struct.field(pytree_node=False)
    observation_spec: Any = flax.struct.field(pytree_node=False, default=None)
    method: ClassVar[str]
    batch_kind: ClassVar[str] = 'transition'

    @property
    def config(self):
        return self.native.config

    @property
    def network(self):
        return self.native.network

    @property
    def rng(self):
        return self.native.rng

    @property
    def action_chunk_length(self):
        return self.config.get('horizon_length',1) if self.config.get('action_chunking',False) else 1

    @property
    def updates(self):
        return self.native.network.step-1

    @classmethod
    def create(cls, seed, observations, actions, config=None):
        module_name, native_name, _ = SOURCES[cls.method]
        module=importlib.import_module(module_name)
        cfg=module.get_config().to_dict()
        cfg.update(copy.deepcopy(dict(config or {})))
        spec=None
        if isinstance(observations,dict):
            from .image_port import observation_spec,pack_image,native_pixels
            spec=observation_spec(observations)
            if cls.method in ('fql','ifql') and cfg.get('encoder') and not spec['state_dim'] and not cfg.get('image_port'):
                spec['native_encoder']=True
                observations=native_pixels(observations,spec)
                cfg['native_image_dict']=True
            else:
                # Explicitly labeled extension, including legitimate state fusion.
                observations=pack_image(observations,spec)
                cfg['image_encoder']=spec
                cfg['image_port']='new_per_network_cnn'
                cfg['encoder']=None
        if cfg.get('strict_offline',True) is not True:
            raise ValueError('These adapters accept fixed offline data only')
        if cls.method=='qam' and (cfg.get('fql_alpha',0)!=0 or cfg.get('edit_scale',0)!=0):
            raise ValueError('Canonical qam requires fql_alpha=edit_scale=0; variants need separate identities')
        if cls.method in ('fbrac', 'fin'):
            if not np.isfinite(cfg['alpha']) or cfg['alpha'] <= 0:
                raise ValueError('FBRAC alpha must be finite and positive (source loss divides Q loss by alpha)')
            for name in ('flow_steps', 'best_of_n'):
                if type(cfg[name]) is not int or cfg[name] < 1:
                    raise ValueError(f'FBRAC requires positive integer {name}')
            # The source Value network removes its ensemble axis at one head;
            # FBRAC's mean/std reductions require that axis to be present.
            if type(cfg['num_qs']) is not int or cfg['num_qs'] < 2:
                raise ValueError('FBRAC num_qs must be an integer >= 2 for the source ensemble reduction')
            horizon=cfg.get('horizon_length')
            if horizon is not None and (type(horizon) is not int or horizon < 1):
                raise ValueError('FBRAC horizon_length must be a positive integer')
        if cls.method=='qsm_offline_port' and cfg.get('actor_loss_type')!='qsm':
            raise ValueError('qsm_offline_port cannot be relabeled DAC')
        if cls.method=='qflow' and cfg.get('actor_loss_type')!='grad':
            raise ValueError('Canonical qflow uses gradient matching; native bptt ablation has an undefined variable')
        if cls.method=='qflow' and cfg.get('encoder') is not None:
            raise ValueError('Native Q-Flow bypasses its encoder during losses; use the explicit image port')
        if cls.batch_kind=='qam_sequence':
            cfg['horizon_length']=cfg.get('horizon_length') or 1
            if cfg.get('encoder') is not None:
                raise ValueError('This native state kernel needs the separately identified image-port adapter')
        cfg=frozen_values(cfg)
        observations=jnp.asarray(observations);actions=jnp.asarray(actions)
        if actions.ndim==1:
            observations=observations[None];actions=actions[None]
        if actions.ndim!=2 or observations.shape[0]!=actions.shape[0]:
            raise ValueError('create expects matching examples [B,...] and continuous actions [B,A]')
        obs_shape=tuple(observations.shape[1:]);action_dim=actions.shape[-1]
        if cls.batch_kind=='qam_sequence':
            if len(obs_shape)!=1:
                raise ValueError('Native QAM/QSM kernels require state vectors; use the explicit image port')
            ex_obs,ex_actions=observations[0],actions[0]
        else:
            ex_obs,ex_actions=observations,actions
        native_cls=getattr(module,native_name)
        if (spec is not None and not spec.get('native_encoder')) or cfg.get('inner_hidden_dims') is not None:
            from .image_port import native_create_with_encoders
            native=native_create_with_encoders(native_cls,seed,ex_obs,ex_actions,cfg,spec)
        else:
            if cfg.get('image_port'):
                raise ValueError('Image-port checkpoint requires the declared pixels/state dictionary')
            native=native_cls.create(seed,ex_obs,ex_actions,cfg)
        from .target_variants import initialize
        native=initialize(native, observations, actions, cls.method)
        return cls(native=native,observation_shape=obs_shape,action_dim=action_dim,
                   observation_spec=flax.core.freeze(spec) if spec is not None else None)

    def prepare_batch(self,batch):
        names=['observations','actions','rewards','masks','next_observations']
        if self.observation_spec is not None:
            result={k:jnp.asarray(self.prepare_observations(batch[k]) if k in ('observations','next_observations') else batch[k]) for k in names}
        else:
            result={k:jnp.asarray(batch[k]) for k in names}
        if self.batch_kind=='qam_sequence':
            horizon=self.config['horizon_length']
            if result['actions'].ndim==2:
                if horizon!=1:
                    raise ValueError('Native chunk losses require an audited cumulative-return sequence batch')
                for name in ('actions','rewards','masks','next_observations'):
                    result[name]=jnp.expand_dims(result[name],1)
                result['valid']=jnp.ones_like(result['masks'])
            else:
                if result['actions'].shape[1]!=horizon:
                    raise ValueError('Sequence horizon differs from native configuration')
                result['valid']=jnp.asarray(batch['valid'])
        return result

    def prepare_observations(self,observations):
        if self.observation_spec is None:return observations
        from .image_port import pack_image,native_pixels
        convert=native_pixels if self.observation_spec.get('native_encoder') else pack_image
        return convert(observations,self.observation_spec)

    def update(self,batch):
        from .target_variants import ValueNetwork, update
        if isinstance(self.native.network, ValueNetwork):
            native,metrics=update(self.native,self.prepare_batch(batch),self.method)
        else:
            native,metrics=self.native.update(self.prepare_batch(batch))
        return self.replace(native=native),metrics

    def sample_actions(self,observations,seed=None,temperature=1.0,**kwargs):
        if seed is None:
            raise ValueError('Evaluation requires an explicit independent PRNG key')
        seed=jax.random.PRNGKey(int(seed)) if isinstance(seed,(int,np.integer)) else seed
        if self.observation_spec is not None:
            observations=self.prepare_observations(observations)
        observations=jnp.asarray(observations)
        if self.method=='ifql' and observations.ndim>len(self.observation_shape):
            # Upstream IFQL's rejection sampler is single-observation only.
            # Vmap that exact decision function with independent per-state keys.
            leading=observations.shape[:-len(self.observation_shape)]
            flat=observations.reshape((-1,)+self.observation_shape)
            keys=jax.random.split(seed,len(flat))
            actions=jax.vmap(lambda o,k:self.native.sample_actions(o,seed=k,temperature=temperature))(flat,keys)
            actions=actions.reshape(leading+(self.action_dim,))
        elif self.batch_kind=='qam_sequence':
            actions=self.native.sample_actions(observations,rng=seed)
        else:
            actions=self.native.sample_actions(observations,seed=seed,temperature=temperature)
        if self.action_chunk_length>1:
            actions=actions.reshape(actions.shape[:-1]+(self.action_chunk_length,self.action_dim))
        return actions

    def state_dict(self):
        return {'format':1,'method':self.method,'source_commit':SOURCES[self.method][2],
                'config':dict(self.config),'observation_shape':self.observation_shape,
                'action_dim':self.action_dim,'updates':int(self.updates),
                'observation_spec':dict(self.observation_spec) if self.observation_spec is not None else None,
                'native_state':jax.device_get(flax.serialization.to_state_dict(self.native))}

    def sample_trace(self, observations, seed):
        from .traces import sample_trace
        if self.observation_spec is not None:
            observations=self.prepare_observations(observations)
        seed=jax.random.PRNGKey(int(seed)) if isinstance(seed,(int,np.integer)) else seed
        return sample_trace(self, observations, seed)

    def inference_cost(self, **kwargs):
        candidates=self.config['num_samples'] if self.method=='ifql' else self.config.get('best_of_n',1)
        if self.method in ('fql','qflow','qsm_offline_port'):
            candidates=1
        steps=1 if self.method=='fql' else self.config['diffusion_steps'] if self.method=='qsm_offline_port' else self.config['flow_steps']
        # Counts are scalar per candidate NFE, plus batched network invocation
        # counts. A vectorized candidate evaluation still incurs N candidates.
        ranked=self.method in ('ifql','qam','fbrac','fin','qflow_advanced')
        ensembles=self.config['num_qs'] if self.method in ('qam','fbrac','fin','qsm_offline_port','qflow_advanced') else self.config['num_ensembles'] if self.method=='qflow' else 2
        multiplier=2 if self.method=='qam' and self.config['residual'] and self.config['inv_temp']!=0 else 1
        return dict(candidate_count=candidates,actor_calls=steps*multiplier,nfe=steps*candidates*multiplier,
                    critic_evaluations=candidates if ranked else 0,
                    critic_ensemble_size=ensembles,
                    action_chunk_length=self.action_chunk_length)

    @classmethod
    def from_state_dict(cls,state):
        if state['method']!=cls.method or state['source_commit']!=SOURCES[cls.method][2]:
            raise ValueError('Checkpoint method/source identity differs')
        from .image_port import blank_observations
        agent=cls.create(0,blank_observations(state['observation_shape'],state.get('observation_spec')),
                         np.zeros((1,state['action_dim']),dtype=np.float32),state['config'])
        native=flax.serialization.from_state_dict(agent.native,state['native_state'])
        agent=agent.replace(native=native)
        if int(agent.updates)!=state['updates']:
            raise ValueError('Checkpoint update counter differs from optimizer state')
        return agent


class FQLAgent(FlowAdapter):
    method: ClassVar[str]='fql'


class FBRACAgent(FlowAdapter):
    method: ClassVar[str]='fbrac'
    batch_kind: ClassVar[str]='qam_sequence'


class FINAgent(FlowAdapter):
    method: ClassVar[str]='fin'
    batch_kind: ClassVar[str]='qam_sequence'


class IFQLAgent(FlowAdapter):
    method: ClassVar[str]='ifql'


class QAMAgent(FlowAdapter):
    method: ClassVar[str]='qam'
    batch_kind: ClassVar[str]='qam_sequence'


class QSMOfflineAgent(FlowAdapter):
    method: ClassVar[str]='qsm_offline_port'
    batch_kind: ClassVar[str]='qam_sequence'


class QFlowAgent(FlowAdapter):
    method: ClassVar[str]='qflow'


class QFlowAdvancedAgent(FlowAdapter):
    method: ClassVar[str]='qflow_advanced'
    batch_kind: ClassVar[str]='qam_sequence'
