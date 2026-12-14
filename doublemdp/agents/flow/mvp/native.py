"""Offline Mean Velocity Policy (MVP), implemented from the paper and public kernel.

The released implementation uses data at t=0 and noise at t=1. The ordered
pair (t,r) conditions one mean-velocity call from t down to r.
"""
from typing import Any

import flax
import jax
import jax.numpy as jnp
import ml_collections
import optax

from ..flax_utils import ModuleDict, TrainState, nonpytree_field
from ..fql.networks import ActorVectorField, Value


class MVPAgent(flax.struct.PyTreeNode):
    rng: Any
    network: Any
    config: Any = nonpytree_field()

    def _actions(self, batch):
        actions = batch['actions']
        if self.config['action_chunking']:
            return actions.reshape(actions.shape[0], -1)
        return actions[:, 0]

    def _aggregate(self, qs):
        return qs.min(axis=0) if self.config['q_agg'] == 'min' else qs.mean(axis=0)

    def deployment_trace(self, observations, key):
        """Sample all candidates together and keep the online critic's choice."""
        count = self.config['actor_num_samples']
        width = self.config['action_dim']
        if self.config['action_chunking']:
            width *= self.config['horizon_length']
        noise = jax.random.normal(key, (*observations.shape[:-1], count, width))
        obs = jnp.broadcast_to(observations[..., None, :], (*noise.shape[:-1], observations.shape[-1]))
        ones = jnp.ones_like(noise[..., :1])
        times = jnp.concatenate((ones, jnp.zeros_like(ones)), axis=-1)
        raw = noise - self.network.select('actor_mean_flow')(obs, noise, times)
        candidates = jnp.clip(raw, -1, 1)
        scores = self._aggregate(self.network.select('critic')(obs, candidates))
        index = jnp.argmax(scores, axis=-1)

        def selected(array):
            return jnp.take_along_axis(array, index[..., None, None], axis=-2)[..., 0, :]

        return dict(noise=selected(noise), raw_actions=selected(raw), actions=selected(candidates),
                    candidate_actions=candidates, candidate_q=scores, selected_index=index)

    @jax.jit
    def sample_actions(self, observations, rng):
        return self.deployment_trace(observations, rng)['actions']

    def actor_loss(self, batch, grad_params, rng):
        actions = self._actions(batch)
        _, noise_key, time_key = jax.random.split(rng, 3)
        noise = jax.random.normal(noise_key, actions.shape)
        _, pair_key = jax.random.split(time_key)
        draws = jax.nn.sigmoid(jax.random.normal(pair_key, (len(actions), 2)) - 0.4)
        end, start = draws.min(-1, keepdims=True), draws.max(-1, keepdims=True)
        velocity = noise - actions
        latent = actions * (1 - start) + noise * start

        # Both losses see the same transitions, Gaussian samples and start times.
        # Their endpoints differ. At r=t the derivative term vanishes exactly.
        obs = jnp.tile(batch['observations'], (2, 1))
        end = jnp.concatenate((end, start))
        start = jnp.tile(start, (2, 1))
        velocity = jnp.tile(velocity, (2, 1))
        latent = jnp.tile(latent, (2, 1))
        model = self.network.select('actor_mean_flow')

        def predict(x, t):
            return model(obs, x, jnp.concatenate((t, end), -1), params=grad_params)

        predicted, derivative = jax.jvp(predict, (latent, start), (velocity, jnp.ones_like(start)))
        target = jax.lax.stop_gradient(velocity - (start - end) * derivative)
        squared = jnp.square(predicted - target)
        weighted = squared * jax.lax.stop_gradient(jax.lax.rsqrt(squared + 1e-3))
        mean_flow, instantaneous = jnp.split(weighted, 2)

        def reduce(values):
            if self.config['action_chunking']:
                values = values.reshape(len(actions), self.config['horizon_length'], self.config['action_dim'])
                values = values * batch['valid'][..., None]
            return values.mean()

        mean_flow, instantaneous = reduce(mean_flow), reduce(instantaneous)
        total = mean_flow + self.config['ivc_weight'] * instantaneous
        return total, dict(actor_loss=total, mean_flow_loss=mean_flow, ivc_loss=instantaneous)

    def critic_loss(self, batch, grad_params, rng):
        future_obs = batch['next_observations'][:, -1]
        future_action = self.sample_actions(future_obs, rng=jax.random.split(rng)[1])
        future = self._aggregate(self.network.select('target_critic')(future_obs, future_action))
        discount = self.config['discount'] ** self.config['horizon_length']
        target = jax.lax.stop_gradient(batch['rewards'][:, -1] + discount * batch['masks'][:, -1] * future)
        qs = self.network.select('critic')(batch['observations'], self._actions(batch), params=grad_params)
        loss = (jnp.square(qs - target) * batch['valid'][:, -1]).mean()
        return loss, dict(critic_loss=loss, q_mean=qs.mean(), q_min=qs.min(), q_max=qs.max())

    @jax.jit
    def update(self, batch):
        next_key, loss_key = jax.random.split(self.rng)
        _, actor_key, critic_key = jax.random.split(loss_key, 3)

        def objective(params):
            actor, actor_info = self.actor_loss(batch, params, actor_key)
            critic, critic_info = self.critic_loss(batch, params, critic_key)
            info = {f'actor/{k}': v for k, v in actor_info.items()}
            info.update({f'critic/{k}': v for k, v in critic_info.items()})
            return actor + critic, info

        network, metrics = self.network.apply_loss_fn(objective)
        # The released EMA reads the critic from before the optimizer step.
        old = self.network.params
        network.params['modules_target_critic'] = optax.incremental_update(
            old['modules_critic'], old['modules_target_critic'], self.config['tau'])
        return self.replace(network=network, rng=next_key), metrics

    @classmethod
    def create(cls, seed, ex_observations, ex_actions, config):
        import math
        cfg = dict(config, ob_dims=ex_observations.shape, action_dim=ex_actions.shape[-1])
        for key, minimum in (('actor_num_samples', 1), ('num_qs', 2), ('horizon_length', 1)):
            if type(cfg[key]) is not int or cfg[key] < minimum:
                raise ValueError(f'MVP {key} must be an integer >= {minimum}')
        if cfg['q_agg'] not in ('mean', 'min'):
            raise ValueError('MVP q_agg must be mean or min')
        if not math.isfinite(cfg['ivc_weight']) or cfg['ivc_weight'] < 0:
            raise ValueError('MVP ivc_weight must be finite and nonnegative')
        key, init = jax.random.split(jax.random.PRNGKey(seed))
        full = jnp.tile(ex_actions, cfg['horizon_length'] if cfg['action_chunking'] else 1)
        critic = Value(cfg['value_hidden_dims'], cfg['layer_norm'], cfg['num_qs'])
        actor = ActorVectorField(cfg['actor_hidden_dims'], full.shape[-1], cfg['actor_layer_norm'])
        # Flax needs separate module instances for online and target parameters.
        definition = ModuleDict(dict(actor_mean_flow=actor, critic=critic, target_critic=critic.clone()))
        times = jnp.zeros((*full.shape[:-1], 2), full.dtype)
        params = definition.init(init, actor_mean_flow=(ex_observations, full, times),
                                 critic=(ex_observations, full), target_critic=(ex_observations, full))['params']
        params['modules_target_critic'] = params['modules_critic']
        network = TrainState.create(definition, params, tx=optax.adam(cfg['lr']))
        return cls(key, network, flax.core.freeze(cfg))


def get_config():
    return ml_collections.ConfigDict(dict(
        agent_name='mvp', lr=3e-4, batch_size=256, actor_hidden_dims=(512,)*4,
        value_hidden_dims=(512,)*4, layer_norm=True, actor_layer_norm=False,
        num_qs=2, q_agg='mean', tau=.005, discount=.99, actor_num_samples=32,
        horizon_length=1, action_chunking=True, ivc_weight=1.0, encoder=None))
