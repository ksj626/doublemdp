"""Strict-offline adapter for FAC's two-stage author implementation."""
from copy import deepcopy
from typing import Any
import flax
import jax
import jax.numpy as jnp
import numpy as np

from . import native
from doublemdp.agents.common.target_learning import options
from doublemdp.agents.flow.adapters import frozen_values
from doublemdp.agents.flow.image_port import (
    blank_observations, observation_spec, pack_image, native_pixels,
    native_create_with_encoders,
)

SOURCE_COMMIT = 'c05939f1c21fa6bba7a5225e1845cbcc407ba559'


class FACAgent(flax.struct.PyTreeNode):
    native: Any
    observation_shape: Any = flax.struct.field(pytree_node=False)
    action_dim: int = flax.struct.field(pytree_node=False)
    observation_spec: Any = flax.struct.field(pytree_node=False, default=None)
    method = 'fac'
    batch_kind = 'transition'

    @property
    def network(self):
        return self.native.ac_network

    @property
    def config(self):
        return self.native.config

    @property
    def rng(self):
        return self.native.rng

    @property
    def updates(self):
        return self.native.ac_network.step - 1

    @property
    def pretraining_updates(self):
        return self.native.bc_network.step - 1

    @property
    def action_chunk_length(self):
        return 1

    @classmethod
    def create(cls, seed, observations, actions, config=None):
        cfg = native.get_config().to_dict()
        cfg.update(epoch_flow_proxy=250, bc_pretrain_steps=None, bc_batch_size=None,
                   density_batch_size=None, density_cache_seed=None)
        cfg.update(deepcopy(dict(config or {})))
        if cfg.get('strict_offline', True) is not True:
            raise ValueError('FAC adapter supports fixed offline data only')
        options(cfg)
        for key in ('flow_steps', 'logp_hutch_probes'):
            if type(cfg[key]) is not int or cfg[key] < 1:
                raise ValueError(f'FAC {key} must be a positive integer')
        if type(cfg['num_critics']) is not int or cfg['num_critics'] < 2:
            raise ValueError('FAC requires num_critics >= 2 for its explicit ensemble axis')
        if cfg['fac_threshold'] not in ('batch_adaptive','batch_wide_constant','dataset_wide_constant'):
            raise ValueError('Unknown FAC density-threshold scheme')
        if cfg['logp_method'] not in ('exact','hutch-rade','hutch-gaus'):
            raise ValueError('FAC density method must be exact, hutch-rade or hutch-gaus')
        if cfg['weight_type'] not in ('linear','logarithmic','convex','concave'):
            raise ValueError('Unknown FAC penalty weight')
        for key in ('fac_alpha','fac_lambda'):
            if not np.isfinite(cfg[key]) or cfg[key] < 0:
                raise ValueError(f'FAC {key} must be finite and nonnegative')
        spec = None
        if isinstance(observations, dict):
            spec = observation_spec(observations)
            if cfg.get('encoder') and not spec['state_dim'] and not cfg.get('image_port'):
                spec['native_encoder'] = True
                observations = native_pixels(observations, spec)
                cfg['native_image_dict'] = True
            else:
                observations = pack_image(observations, spec)
                cfg.update(image_encoder=spec, image_port='new_per_network_cnn', encoder=None)
        cfg = frozen_values(cfg)
        observations, actions = jnp.asarray(observations), jnp.asarray(actions)
        if actions.ndim == 1:
            observations, actions = observations[None], actions[None]
        if actions.ndim != 2 or len(observations) != len(actions):
            raise ValueError('FAC examples must have matching batch dimensions and vector actions')
        if spec is not None and not spec.get('native_encoder'):
            model = native_create_with_encoders(native.FACAgent, seed, observations, actions, cfg, spec)
        else:
            model = native.FACAgent.create(seed, observations, actions, cfg)
        from doublemdp.agents.flow.target_variants import initialize
        model = initialize(model, observations, actions, 'fac')
        return cls(model, tuple(observations.shape[1:]), actions.shape[-1],
                   flax.core.freeze(spec) if spec is not None else None)

    def prepare_observations(self, observations):
        if self.observation_spec is None:
            return observations
        convert = native_pixels if self.observation_spec.get('native_encoder') else pack_image
        return convert(observations, self.observation_spec)

    def prepare_batch(self, batch, *, density=False):
        result = {key: jnp.asarray(self.prepare_observations(batch[key]) if key in
                  ('observations','next_observations') else batch[key])
                  for key in ('observations','actions','rewards','masks','next_observations')}
        if density:
            for key in ('estimated_logp', 'estimated_logp_min'):
                if key not in batch:
                    raise ValueError('FAC AC training requires the frozen full-dataset density cache: missing '+key)
                result[key] = jnp.asarray(batch[key])
        return result

    def pretrain(self, batch):
        model, info = self.native.update(self.prepare_batch(batch), mode='train_bc')
        return self.replace(native=model), info

    def update(self, batch):
        prepared = self.prepare_batch(batch, density=True)
        from doublemdp.agents.flow.target_variants import ValueNetwork, update
        if isinstance(self.network, ValueNetwork):
            model, info = update(self.native, prepared, 'fac')
        else:
            model, info = self.native.update(prepared, mode='train_ac')
        return self.replace(native=model), info

    def estimate_logp(self, observations, actions, key):
        if isinstance(key, (int, np.integer)):
            key = jax.random.PRNGKey(int(key))
        return self.native.logprob_given_actions(
            jnp.asarray(self.prepare_observations(observations)), jnp.asarray(actions),
            rng=key, mode=self.config['logp_method'])

    def sample_actions(self, observations, seed=None, temperature=1., **kwargs):
        if seed is None:
            raise ValueError('FAC evaluation requires an independent explicit key')
        key = jax.random.PRNGKey(int(seed)) if isinstance(seed,(int,np.integer)) else seed
        return self.native.sample_actions(jnp.asarray(self.prepare_observations(observations)), seed=key, temperature=temperature)

    def sample_trace(self, observations, seed):
        key = jax.random.PRNGKey(int(seed)) if isinstance(seed,(int,np.integer)) else seed
        obs = jnp.asarray(self.prepare_observations(observations))
        if obs.ndim != len(self.observation_shape):
            raise ValueError('FAC traces accept one observation with an explicit sampling key')
        action_key, _ = jax.random.split(key)
        noise = jax.random.normal(action_key, (self.action_dim,))
        raw = self.network.select('actor_onestep')(obs, noise)
        return dict(noise=noise, raw_actions=raw, actions=self.native.sample_actions(obs, seed=key))

    def inference_cost(self, **kwargs):
        return dict(candidate_count=1,actor_calls=1,nfe=1,critic_evaluations=0,
                    critic_ensemble_size=self.config['num_critics'],action_chunk_length=1)

    def state_dict(self):
        return dict(format=1, method=self.method, source_commit=SOURCE_COMMIT,
            config=dict(self.config), observation_shape=self.observation_shape,
            observation_spec=dict(self.observation_spec) if self.observation_spec is not None else None,
            action_dim=self.action_dim, updates=int(self.updates), pretraining_updates=int(self.pretraining_updates),
            native_state=jax.device_get(flax.serialization.to_state_dict(self.native)))

    @classmethod
    def from_state_dict(cls, state):
        if state['method'] != cls.method or state['source_commit'] != SOURCE_COMMIT:
            raise ValueError('FAC checkpoint method/source identity differs')
        agent = cls.create(0, blank_observations(state['observation_shape'], state.get('observation_spec')),
                           np.zeros((1, state['action_dim']),np.float32), state['config'])
        agent = agent.replace(native=flax.serialization.from_state_dict(agent.native, state['native_state']))
        if int(agent.updates) != state['updates'] or int(agent.pretraining_updates) != state['pretraining_updates']:
            raise ValueError('FAC optimizer and lifecycle counters differ from checkpoint')
        return agent
