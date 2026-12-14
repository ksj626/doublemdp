"""FIN: FBRAC architecture with cross-transition inner-value TD.

The dataset side reverses the current actor's ODE from the dataset action.
The successor side is an actual current-policy ODE/SDE prefix. The actor maximizes the value
after one local Euler step, with FBRAC's original flow-matching loss scaling.
"""
import copy
import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import optax

from ..fbrac.native import FBRACAgent, get_config as fbrac_config
from ..flax_utils import ModuleDict, TrainState
from ..qam.networks import ActorVectorField, Value
from .chain import flow_prefix, reverse_flow


class TimeValue(nn.Module):
    """Keep the FBRAC critic architecture, adding one scalar time input.

    A missing time denotes the environment-action endpoint t=1. This preserves
    the shared endpoint ranking and Bellman-diagnostic interface.
    """
    base: nn.Module

    def __call__(self, observations, actions, times=None, **kwargs):
        if times is None:
            times = jnp.ones_like(actions[..., :1])
        return self.base(observations, jnp.concatenate([actions, times], -1), **kwargs)


class VectorField(ActorVectorField):
    """Retain the native parameterization with a stable vector axis at A=1."""
    def __call__(self, observations, actions, times=None, is_encoded=False):
        velocity = super().__call__(observations, actions, times, is_encoded)
        return velocity[..., None] if self.action_dim == 1 else velocity


class FINAgent(FBRACAgent):
    def data_actions(self, batch):
        actions = batch['actions']
        return actions.reshape(actions.shape[0], -1) if self.config['action_chunking'] else actions[:, 0]

    def forward_noising(self, actions, rng):
        noise_key, time_key = jax.random.split(rng)
        noise = jax.random.normal(noise_key, actions.shape)
        time = jax.random.uniform(time_key, actions.shape[:-1] + (1,))
        return (1-time)*noise + time*actions, time, actions-noise

    def current_inputs(self, observations, actions, rng):
        """Current critic state on the reverse ODE, with continuous uniform t."""
        time = jax.random.uniform(rng, actions.shape[:-1] + (1,))
        velocity = lambda x, t: self.network.select('actor_flow')(observations, x, t)
        latent = reverse_flow(velocity, actions, time, self.config['flow_steps'])
        return observations, latent, time

    def bootstrap_inputs(self, observations, rng):
        """Independent discrete time; transport noise with the current actor."""
        time_key, noise_key, path_key = jax.random.split(rng, 3)
        size = observations.shape[0]
        count = self.config['best_of_n']
        dim = self.config['action_dim'] * (self.config['horizon_length'] if self.config['action_chunking'] else 1)
        steps = self.config['flow_steps']
        stops = jax.random.randint(time_key, (size, 1), 0, steps)
        times = stops.astype(observations.dtype)/steps
        if count == 1:
            noise = jax.random.normal(noise_key, (size, dim))
            velocity = lambda x, t: self.network.select('actor_flow')(observations, x, t)
            latent = flow_prefix(velocity, noise, stops, path_key, steps, self.config['bootstrap_chain'])
        else:
            # Preserve best-of-N semantics: rank completed candidate chains at
            # the endpoint, then take the selected chain's actual prefix.
            obs = jnp.repeat(observations[:, None], count, axis=1)
            noise = jax.random.normal(noise_key, (size, count, dim))
            velocity = lambda x, t: self.network.select('actor_flow')(obs, x, t)
            candidate_stops = jnp.broadcast_to(stops[:, None], (size, count, 1))
            prefixes = flow_prefix(velocity, noise, candidate_stops, path_key, steps, self.config['bootstrap_chain'])
            endpoints = flow_prefix(velocity, noise, jnp.full_like(candidate_stops, steps), path_key, steps, self.config['bootstrap_chain'])
            scores = self.network.select('critic')(obs, jnp.clip(endpoints, -1, 1)).mean(0)
            selected = jnp.argmax(scores, axis=-1)
            latent = prefixes[jnp.arange(size), selected]
        return observations, jax.lax.stop_gradient(latent), times

    def td_inputs(self, batch, rng):
        current_key, future_key = jax.random.split(rng)
        current = self.current_inputs(batch['observations'], self.data_actions(batch), current_key)
        future = self.bootstrap_inputs(batch['next_observations'][:, -1], future_key)
        reward = batch['rewards'][:, -1]
        continuation = self.config['discount']**self.config['horizon_length'] * batch['masks'][:, -1]
        return current, future, reward, continuation, batch['valid'][:, -1]

    def critic_loss(self, batch, grad_params, rng):
        current, future, reward, continuation, valid = self.td_inputs(batch, rng)
        next_qs = self.network.select('target_critic')(*future)
        next_q = next_qs.mean(0) - self.config['rho']*next_qs.std(0)
        target = jax.lax.stop_gradient(reward + continuation*next_q)
        q = self.network.select('critic')(*current, params=grad_params)
        loss = (jnp.square(q-target)*valid).mean()
        return loss, dict(critic_loss=loss, q_mean=q.mean(), q_min=q.min(), q_max=q.max(),
                          current_time=current[2].mean(), bootstrap_time=future[2].mean())

    def actor_loss(self, batch, grad_params, rng):
        noisy, time, flow_target = self.forward_noising(self.data_actions(batch), rng)
        velocity = self.network.select('actor_flow')(batch['observations'], noisy, time, params=grad_params)
        valid = batch['valid'][:, -1]
        bc_loss = (jnp.square(velocity-flow_target).mean(-1)*valid).mean()
        dt = jnp.minimum(1/self.config['flow_steps'], 1-time)
        local_action = noisy + dt*velocity
        local_time = jnp.minimum(time+dt, 1.)
        # Only the local actor step is differentiated; critic weights are fixed.
        q = self.network.select('critic')(batch['observations'], local_action, local_time).mean(0)
        q_loss = -(q*valid).mean()
        loss = bc_loss + q_loss/self.config['alpha']
        return loss, dict(actor_loss=loss, bc_flow_loss=bc_loss, q_loss=q_loss, local_q=q.mean())

    @classmethod
    def create(cls, seed, ex_observations, ex_actions, config):
        config = dict(config)
        if config.get('bootstrap_chain', 'sde') not in ('ode', 'sde'):
            raise ValueError('FIN bootstrap_chain must be ode or sde')
        rng, init_rng = jax.random.split(jax.random.PRNGKey(seed))
        full_actions = jnp.concatenate([ex_actions]*config['horizon_length'], -1) if config['action_chunking'] else ex_actions
        times = full_actions[..., :1]
        critic = TimeValue(Value(hidden_dims=config['value_hidden_dims'],
            layer_norm=config['value_layer_norm'], num_ensembles=config['num_qs']))
        actor = VectorField(hidden_dims=config['actor_hidden_dims'], action_dim=full_actions.shape[-1],
            layer_norm=config['actor_layer_norm'])
        definition = ModuleDict(dict(actor_flow=actor, critic=critic, target_critic=copy.deepcopy(critic)))
        params = definition.init(init_rng,
            actor_flow=(ex_observations, full_actions, times),
            critic=(ex_observations, full_actions, times),
            target_critic=(ex_observations, full_actions, times))['params']
        params['modules_target_critic'] = params['modules_critic']
        network = TrainState.create(definition, params, tx=optax.adam(config['lr']))
        config.update(ob_dims=ex_observations.shape, action_dim=ex_actions.shape[-1])
        return cls(rng, network, flax.core.freeze(config))


def get_config():
    config = fbrac_config()
    config.agent_name = 'fin'
    config.alpha = 1.0
    config.bootstrap_chain = 'sde'
    return config
