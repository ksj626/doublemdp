"""Dyadic shortcut actor with cross-transition inner-value TD.

The velocity network parameterizes an endpoint S(s,x,t,h)=x+h*v(s,x,t,h).
FIN's critic reads its smallest-step velocity, including on the reverse ODE.
"""
import math

import flax
import jax
import jax.numpy as jnp
import optax

from ..fin.native import FINAgent, TimeValue, get_config as fin_config
from ..flax_utils import ModuleDict, TrainState
from ..fql.networks import ActorVectorField, Value


class ShortcutVelocity(ActorVectorField):
    steps: int = 8

    def __call__(self, observations, actions, times, span=None):
        # FIN's ODE/SDE routines query the underlying local vector field.
        if span is None:
            span = jnp.full_like(times, 1 / self.steps)
        condition = jnp.concatenate((times, jnp.broadcast_to(span, times.shape)), axis=-1)
        return super().__call__(observations, actions, condition)


def sample_interval(rng, batch_size, steps, *, minimum):
    """Sample h and then t uniformly on the h-aligned grid, with t+h <= 1."""
    scale_key, time_key = jax.random.split(rng)
    shape = (batch_size, 1)
    if minimum:
        width = jnp.ones(shape, dtype=jnp.int32)
    else:
        exponent = jax.random.randint(scale_key, shape, 1, steps.bit_length())
        width = jnp.left_shift(1, exponent)
    span = width / steps
    times = jax.random.randint(time_key, shape, 0, steps // width) * span
    return times, span


class ShourcutAgent(FINAgent):
    def shortcut(self, observations, x, t, h, *, target=False, params=None):
        actor = 'target_actor_flow' if target else 'actor_flow'
        velocity = self.network.select(actor)(observations, x, t, h, params=params)
        return x + h * velocity

    def small_step_loss(self, observations, x, t, direction, valid, params):
        delta = 1 / self.config['flow_steps']
        end = self.shortcut(observations, x, t, delta, params=params)
        regression = (jnp.square(end - (x + delta * direction)).mean(-1) * valid).mean()
        # Fixed critic parameters, differentiable actor endpoint.
        value = (self.network.select('critic')(observations, end, t + delta).mean(0) * valid).mean()
        penalty = (self.config['alpha'] / delta) * regression
        loss = penalty - value
        return loss, dict(small_step_loss=loss, position_mse=regression,
                          weighted_position_penalty=penalty, local_q=value)

    def shortcut_loss(self, observations, x, t, h, valid, params):
        midpoint = self.shortcut(observations, x, t, h / 2, target=True)
        teacher = self.shortcut(observations, midpoint, t + h / 2, h / 2, target=True)
        prediction = self.shortcut(observations, x, t, h, params=params)
        error = jnp.square(prediction - jax.lax.stop_gradient(teacher)).mean(-1)
        loss = (error * valid).mean()
        return loss, dict(consistency_mse=loss)

    def actor_loss(self, batch, grad_params, rng):
        actions = self.data_actions(batch)
        batch_size = actions.shape[0]
        probability = self.config['small_step_fraction']
        # Stratify the two objectives so each receives gradients even with small
        # batches. A singleton row participates in both with independent noise.
        n_small = max(1, min(batch_size - 1, round(batch_size * probability)))
        order_key, local_key, coarse_key = jax.random.split(rng, 3)
        order = jax.random.permutation(order_key, batch_size)

        def examples(indices, key, minimum):
            noise_key, grid_key = jax.random.split(key)
            a = actions[indices]
            noise = jax.random.normal(noise_key, a.shape)
            t, h = sample_interval(grid_key, a.shape[0], self.config['flow_steps'], minimum=minimum)
            x = (1 - t) * noise + t * a
            return (batch['observations'][indices], x, t, a - noise if minimum else h,
                    batch['valid'][indices, -1], grad_params)

        small, info = self.small_step_loss(*examples(order[:n_small], local_key, True))
        coarse_rows = order[n_small:] if batch_size > 1 else order
        consistency, coarse_info = self.shortcut_loss(*examples(coarse_rows, coarse_key, False))
        weighted_small = probability * small
        weighted_consistency = (1 - probability) * self.config['shortcut_weight'] * consistency
        loss = weighted_small + weighted_consistency
        return loss, dict(**info, **coarse_info, weighted_small=weighted_small,
                          weighted_consistency=weighted_consistency, actor_loss=loss)

    @staticmethod
    def _update(agent, batch):
        updated, info = FINAgent._update(agent, batch)
        params = dict(updated.network.params)
        ema = agent.config['actor_ema']
        params['modules_target_actor_flow'] = jax.tree_util.tree_map(
            lambda old, new: ema * old + (1 - ema) * new,
            agent.network.params['modules_target_actor_flow'], params['modules_actor_flow'])
        return updated.replace(network=updated.network.replace(params=params)), info

    def deployment_trace(self, observations, key):
        dim = self.config['action_dim']
        if self.config['action_chunking']:
            dim *= self.config['horizon_length']
        noise = jax.random.normal(key, observations.shape[:-1] + (dim,))
        t = jnp.zeros_like(noise[..., :1])
        raw = self.shortcut(observations, noise, t, 1.)
        return dict(noise=noise, raw_actions=raw, actions=jnp.clip(raw, -1, 1))

    @jax.jit
    def compute_flow_actions(self, observations, noises, params=None):
        t = jnp.zeros_like(noises[..., :1])
        return jnp.clip(self.shortcut(observations, noises, t, 1., params=params), -1, 1)

    @jax.jit
    def sample_actions(self, observations, rng=None):
        return self.deployment_trace(observations, rng)['actions']

    @classmethod
    def create(cls, seed, ex_observations, ex_actions, config):
        config = dict(config)
        steps = config['flow_steps']
        if type(steps) is not int or steps < 2 or steps & (steps - 1):
            raise ValueError('shourcut.flow_steps must be a power of two >= 2')
        if config['bootstrap_chain'] not in ('ode', 'sde'):
            raise ValueError('shourcut.bootstrap_chain must be ode or sde')
        if not (0 < config['small_step_fraction'] < 1 and 0 <= config['actor_ema'] < 1):
            raise ValueError('shourcut requires 0 < small_step_fraction < 1 and 0 <= actor_ema < 1')
        for name in ('alpha', 'shortcut_weight'):
            if not math.isfinite(config[name]) or config[name] <= 0:
                raise ValueError(f'shourcut.{name} must be finite and positive')
        if type(config['num_qs']) is not int or config['num_qs'] < 2 or config['best_of_n'] != 1:
            raise ValueError('shourcut requires at least two critic heads and best_of_n=1')
        rng, key = jax.random.split(jax.random.PRNGKey(seed))
        dim = ex_actions.shape[-1]
        joint = jnp.concatenate([ex_actions] * config['horizon_length'], -1) if config['action_chunking'] else ex_actions
        actor = ShortcutVelocity(hidden_dims=config['actor_hidden_dims'], action_dim=joint.shape[-1],
                                 layer_norm=config['actor_layer_norm'], steps=steps)
        critic = TimeValue(Value(hidden_dims=config['value_hidden_dims'],
                                 layer_norm=config['value_layer_norm'], num_ensembles=config['num_qs']))
        definition = ModuleDict(dict(actor_flow=actor, target_actor_flow=actor.clone(),
                                     critic=critic, target_critic=critic.clone()))
        args = (ex_observations, joint, jnp.zeros_like(joint[..., :1]))
        params = definition.init(key, **{name: args for name in definition.modules})['params']
        for name in ('actor_flow', 'critic'):
            params['modules_target_' + name] = params['modules_' + name]
        network = TrainState.create(definition, params, tx=optax.adam(config['lr']))
        config.update(ob_dims=ex_observations.shape, action_dim=dim)
        return cls(rng, network, flax.core.freeze(config))


def get_config():
    config = fin_config()
    config.agent_name = 'shourcut'
    config.flow_steps = 8
    config.horizon_length = 1
    config.alpha = 8.
    config.num_qs = 2
    config.actor_ema = .999
    config.small_step_fraction = .75
    config.shortcut_weight = 1.
    return config
