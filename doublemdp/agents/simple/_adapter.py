"""Shared numeric input validation and complete JAX-state serialization."""
from copy import deepcopy
import flax.serialization
import jax
import jax.numpy as jnp
import numpy as np


from ._observations import pack_observations, observation_spec, blank_observations


def observations_array(observations):
    if isinstance(observations,dict):return jnp.asarray(pack_observations(observations))
    x=jnp.asarray(observations,dtype=jnp.float32)
    if x.ndim==1:x=x[None]
    if x.ndim!=2:raise ValueError('State observations require rank2; images use the explicit pixels/state dict contract.')
    return x


def numeric_batch(batch):
    required = ('observations', 'actions', 'rewards', 'masks', 'next_observations')
    result = {k: (observations_array(batch[k]) if k in ('observations','next_observations') else jnp.asarray(batch[k], dtype=jnp.float32)) for k in required}
    result['observations'] = observations_array(result['observations'])
    result['next_observations'] = observations_array(result['next_observations'])
    for k in ('rewards', 'masks'):
        result[k] = result[k].reshape(-1)
    if result['actions'].ndim != 2:
        raise ValueError('Continuous vector actions must have shape [batch, action_dim].')
    return result


class JaxAdapter:
    """Restores params, targets, optimizer schedules/moments, and training RNG."""
    model_names = ()
    scalar_names = ('rng',)

    def _init_adapter(self, config, observations, actions):
        self.config = deepcopy(config)
        self.observation_spec = observation_spec(observations)
        self.observation_shape = tuple(pack_observations(observations).shape[1:])
        if self.observation_spec is not None:self.config['image_encoder']=deepcopy(self.observation_spec)
        self.action_shape = tuple(np.shape(actions)[1:])
        self.counters = dict(updates=0, actor_updates=0, critic_updates=0, value_updates=0,
                             sampled_transitions=0, training_environment_interactions=0)

    def state_dict(self):
        native = getattr(self, 'native', self)
        return dict(version=1, config=deepcopy(self.config),
                    observation_shape=self.observation_shape, observation_spec=self.observation_spec, action_shape=self.action_shape,
                    counters=deepcopy(self.counters),
                    models={n: jax.device_get(flax.serialization.to_state_dict(getattr(native, n)))
                            for n in self.model_names},
                    scalars={n: np.asarray(getattr(native, n)) for n in self.scalar_names})

    @classmethod
    def from_state_dict(cls, state):
        obj = cls.create(0, blank_observations(state['observation_shape'],state.get('observation_spec')),
                         np.zeros((1, *state['action_shape']), np.float32), state['config'])
        native = getattr(obj, 'native', obj)
        updates = {n: flax.serialization.from_state_dict(getattr(native, n), s)
                   for n, s in state['models'].items()}
        updates.update({n: (int(s) if isinstance(getattr(native,n),int) else jnp.asarray(s)) for n,s in state['scalars'].items()})
        if hasattr(native, 'replace'):
            obj.native = native.replace(**updates)
        else:
            for n, v in updates.items(): setattr(native, n, v)
        obj.counters = deepcopy(state['counters'])
        return obj

    def _count(self, batch, actor=1, critic=1, value=0):
        self.counters['updates'] += 1
        self.counters['actor_updates'] += actor
        self.counters['critic_updates'] += critic
        self.counters['value_updates'] += value
        self.counters['sampled_transitions'] += len(batch['actions'])

    def __getstate__(self): return self.state_dict()
    def __setstate__(self, state): self.__dict__.update(type(self).from_state_dict(state).__dict__)
