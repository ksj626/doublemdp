"""Optional value updates shared by the ModuleDict flow agents.

The published kernels are used verbatim in native mode. This module owns the
experimental critic optimizer, reference snapshot, and normalization state;
policy losses and policy sampling remain the original agent methods.
"""
from functools import partial
from typing import Any
import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from doublemdp.agents.common.target_learning import options, enabled
from doublemdp.agents.common.target_jax import CrossQCritic

static = partial(flax.struct.field, pytree_node=False)
VALUE_NAMES = ('critic', 'value', 'tc_critic')


def _network(agent):
    return agent.ac_network if hasattr(agent, 'ac_network') else agent.network


def _replace_network(agent, network, **updates):
    updates['ac_network' if hasattr(agent, 'ac_network') else 'network'] = network
    return agent.replace(**updates)


class ScalarCritic(nn.Module):
    base: Any

    @nn.compact
    def __call__(self, *args, **kwargs):
        return self.base(*args, **kwargs)[0]


class ValueNetwork(flax.struct.PyTreeNode):
    """ModuleDict facade with online-only aliases and separate optimizer state."""
    step: Any
    params: Any
    batch_stats: Any
    reference_params: Any
    critic_opt_state: Any
    actor_opt_state: Any
    model_def: Any = static()
    tx: Any = static()
    value_keys: Any = static()
    actor_keys: Any = static()
    settings: Any = static()

    def __call__(self, *args, params=None, name=None, **kwargs):
        if name.startswith('target_') and name[7:] in VALUE_NAMES:
            name = name[7:]
        return self.model_def.apply(
            {'params': self.params if params is None else params,
             'batch_stats': self.batch_stats}, *args, name=name, **kwargs)

    def select(self, name):
        return partial(self, name=name)

    def pair(self, name, current, future, params):
        if self.settings['mode'] != 'crossq':
            return (self.select(name)(*current, params=params),
                    self.select(name)(*future, params=params), self.batch_stats)
        n = current[0].shape[0]
        joint = tuple(jnp.concatenate([x, y], axis=0) for x, y in zip(current, future))
        values, state = self.model_def.apply(
            {'params': params, 'batch_stats': self.batch_stats},
            *joint, name=name, training=True, mutable=['batch_stats'])
        return values[..., :n], values[..., n:], state['batch_stats']


def _normalized(module, settings, ensembles, scalar=False):
    # Keep a source image encoder around the normalized value head.
    if hasattr(module, 'base'):
        return module.clone(base=_normalized(module.base, settings, ensembles, scalar))
    value = CrossQCritic(
        hidden_dims=tuple(module.hidden_dims), num_ensembles=ensembles,
        encoder=getattr(module, 'encoder', None),
        momentum=settings['normalization_momentum'],
        epsilon=settings['normalization_epsilon'],
        warmup=settings['normalization_warmup'], activation=nn.gelu)
    return ScalarCritic(value) if scalar else value


def initialize(agent, observations, actions, method):
    if not enabled(agent.config):
        return agent
    settings = options(agent.config)
    network = _network(agent)
    params = {k: v for k, v in network.params.items()
              if not (k.startswith('modules_target_') and k.removeprefix('modules_target_') in VALUE_NAMES)}
    modules = dict(network.model_def.modules)
    value_keys = tuple(k for k in params if k.removeprefix('modules_') in VALUE_NAMES)
    actor_keys = tuple(k for k in params if k not in value_keys and not k.startswith('modules_target_'))
    batch_stats = {}
    definition = network.model_def
    if settings['mode'] == 'crossq':
        obs = jnp.atleast_2d(observations)
        act = jnp.atleast_2d(actions)
        rql = method in ('rql', 'adjointer')
        sequence = method in ('qam', 'fbrac', 'fin', 'shourcut', 'mvp', 'qsm_offline_port', 'qflow_advanced')
        horizon = agent.config.get('h', 1) if rql else agent.config.get('horizon_length', 1) if sequence and agent.config.get('action_chunking') else 1
        act = jnp.concatenate([act] * horizon, axis=-1)
        # The inner Q-Flow head is a distillation model, not a Bellman
        # bootstrap. Keep its source architecture and loss; only the outer
        # TD critic receives CrossQ normalization.
        normalized_keys = tuple(k for k in value_keys if k != 'modules_tc_critic')
        for i, key in enumerate(normalized_keys):
            name = key.removeprefix('modules_')
            scalar = method == 'ifql' and name == 'value'
            original = modules[name]
            while hasattr(original, 'base'):
                original = original.base
            ensembles = getattr(original, 'num_ensembles', 1 if scalar else 2)
            modules[name] = _normalized(modules[name], settings, ensembles, scalar)
        definition = definition.clone(modules=modules)
        for i, key in enumerate(normalized_keys):
            name = key.removeprefix('modules_')
            if rql:
                inputs = (jnp.concatenate([obs, act, act[..., :1]], -1),)
            elif name == 'value':
                inputs = (obs,)
            elif name == 'tc_critic':
                inputs = (obs, act, agent._get_time_features(act[..., :1]))
            else:
                inputs = (obs, act)
            variables = definition.init(jax.random.fold_in(agent.rng, 7919+i), *inputs, name=name)
            params[key] = variables['params'][key]
            batch_stats.update(variables['batch_stats'])
    values = {k: params[k] for k in value_keys}
    actors = {k: params[k] for k in actor_keys}
    reference = values if settings['mode'] == 'functional_regularized' else {}
    network = ValueNetwork(network.step, params, batch_stats, reference,
                           network.tx.init(values), network.tx.init(actors),
                           definition, network.tx, value_keys, actor_keys,
                           flax.core.freeze(settings))
    return _replace_network(agent, network)


def _aggregate(q, config, method):
    if method in ('qam', 'fbrac', 'fin', 'shourcut', 'qsm_offline_port', 'rql', 'adjointer', 'qflow_advanced'):
        return q.mean(0) - config['rho'] * q.std(0)
    return q.min(0) if config.get('q_agg') == 'min' else q.mean(0)


def _rql_inputs(agent, batch, rng):
    cfg = agent.config
    _, noise_key, uniform_key, discrete_key = jax.random.split(rng, 4)
    future = (agent.bootstrap_state(batch['observations'][-1], noise_key),)
    size = batch['actions'].shape[1]
    duration = jnp.concatenate([jax.random.uniform(uniform_key, (size//2,)),
        jax.random.randint(discrete_key, (size//2,), 0, cfg['flow_steps']+1)/cfg['flow_steps']])
    latent = batch['actions'][:cfg['h']].transpose(1, 0, 2).reshape(size, -1)
    time = jnp.ones((size, 1))
    for _ in range(cfg['flow_steps']):
        velocity = agent.network.select('actor')(jnp.concatenate([batch['observations'][0], latent, time], -1)).mode()
        latent = latent - velocity * duration[:, None]/cfg['flow_steps']
        time = time - duration[:, None]/cfg['flow_steps']
    current = (jnp.concatenate([batch['observations'][0], jax.lax.stop_gradient(latent), time], -1),)
    shifted = jnp.concatenate([jnp.zeros_like(batch['terminals'][:1]), batch['terminals'][:-1]], 0)
    reward = (batch['rewards'] * cfg['discount_mul'][:, None] * (1-shifted)).sum(0)
    weight = (shifted.sum(0) <= 1).astype(reward.dtype)
    return current, future, reward, cfg['discount']**cfg['h'] * batch['masks'][-2], weight


def _inputs(agent, batch, rng, method):
    cfg = agent.config
    if method in ('fin', 'shourcut'):
        return agent.td_inputs(batch, rng)
    if method in ('rql', 'adjointer'):
        return _rql_inputs(agent, batch, rng)
    sequential = method in ('qam', 'fbrac', 'mvp', 'qsm_offline_port', 'qflow_advanced')
    obs, actions = batch['observations'], batch['actions']
    if sequential:
        actions = actions.reshape(actions.shape[0], -1) if cfg['action_chunking'] else actions[:, 0]
        future_obs = batch['next_observations'][:, -1]
        reward = batch['rewards'][:, -1]
        continuation = cfg['discount']**cfg['horizon_length'] * batch['masks'][:, -1]
        weight = batch['valid'][:, -1]
        key = jax.random.split(rng)[1] if method in ('fbrac', 'mvp') else rng
        if method == 'qflow_advanced':
            key = jax.random.split(rng, 4)[1]
            future_actions = agent._sample_policy_actions(future_obs, rng=key)
        else:
            future_actions = agent.sample_actions(future_obs, rng=key)
    else:
        future_obs = batch['next_observations']
        reward = cfg.get('reward_scale', 1.) * batch['rewards']
        continuation = cfg['discount'] * batch['masks']
        weight = jnp.ones_like(reward)
        key = jax.random.split(rng, 4 if method == 'qflow' else 3 if method == 'fac' else 2)[1]
        if method == 'ifql':
            future_actions = jax.vmap(lambda o, k: agent.sample_actions(o, seed=k))(
                future_obs, jax.random.split(key, len(future_obs)))
        else:
            future_actions = agent.sample_actions(future_obs, seed=key)
    return (obs, actions), (future_obs, jnp.clip(future_actions, -1, 1)), reward, continuation, weight


def _penalty(network, name, current, future, q, next_q, params, settings, weight):
    if settings['mode'] == 'self_regularized':
        anchor = network.select(name)(*future)
        return settings['self_regularized_weight'] * jnp.mean(jnp.square(next_q-jax.lax.stop_gradient(anchor)))
    if settings['mode'] == 'functional_regularized':
        reference = {**network.params, **network.reference_params}
        anchor = network.select(name)(*current, params=reference)
        return settings['kappa'] * jnp.mean(jnp.square(q-jax.lax.stop_gradient(anchor))*weight)
    return jnp.array(0.)


@partial(jax.jit, static_argnames=('method',))
def update(agent, batch, method):
    """One outer update; self-regularization performs critic-only inner steps."""
    network = _network(agent)
    cfg, settings = agent.config, network.settings
    new_rng, rng = jax.random.split(agent.rng)
    _, actor_rng, critic_rng = jax.random.split(rng, 3)
    if method == 'ifql':
        actor_rng = jax.random.split(rng)[1]
    rql = method in ('rql', 'adjointer')
    current, future, reward, continuation, weight = _inputs(agent, batch, rng if rql else critic_rng, method)
    name = 'value' if rql else 'critic'
    frozen_next = network.select('value' if method == 'ifql' else name)(*(future[:1] if method == 'ifql' else future))
    if method != 'ifql':
        frozen_next = _aggregate(frozen_next, cfg, method)
    target = jax.lax.stop_gradient(reward + continuation*frozen_next)
    frozen_q = network.select('critic')(*current).min(0) if method == 'ifql' else None

    def critic_loss(values, stats):
        params = {**network.params, **values}
        live = network.replace(batch_stats=stats)
        q, next_q, new_stats = live.pair(name, current, future, params)
        y = target
        if settings['mode'] == 'crossq' and method != 'ifql':
            y = jax.lax.stop_gradient(reward+continuation*_aggregate(next_q, cfg, method))
        error = y-q
        td = jnp.mean((jnp.where(error >= 0, cfg['expectile'], 1-cfg['expectile']) if rql else 1) * error**2 * weight)
        if method == 'ifql':
            v, nv, new_stats = live.replace(batch_stats=new_stats).pair('value', current[:1], future[:1], params)
            y = jax.lax.stop_gradient(reward+continuation*nv) if settings['mode'] == 'crossq' else target
            td = jnp.square(q-y).sum(0).mean()
            advantage = (jax.lax.stop_gradient(q.min(0)) if settings['mode'] == 'crossq' else frozen_q)-v
            td += jnp.mean(jnp.where(advantage >= 0, cfg['expectile'], 1-cfg['expectile']) * advantage**2)
            reg = _penalty(network, 'value', current[:1], future[:1], v, nv, params, settings, weight)
            # The expectile bootstrap uses Q(s,a), not Q(s',a').
            if settings['mode'] == 'self_regularized':
                reg += settings['self_regularized_weight']*jnp.square(q-network.select('critic')(*current)).sum(0).mean()
            else:
                reg += q.shape[0]*_penalty(network, name, current, future, q, next_q, params, settings, weight)
        else:
            reg = _penalty(network, name, current, future, q, next_q, params, settings, weight)
        if method in ('qflow', 'qflow_advanced'):
            # Retain the source inner-value distillation objective. Its target
            # is now the online outer critic through ValueNetwork's alias.
            _, native_info = agent.critic_loss(batch, params, critic_rng)
            td += native_info['distillation_loss']
        conservative = jnp.array(0.)
        if method == 'fac':
            # The source FAC density-weighted critic penalty is independent of
            # the bootstrap variant. Its frozen BC model/cache remain intact.
            _, native_info = agent.critic_loss(batch, params, critic_rng)
            conservative = native_info['penalty_mean']
        loss = td+reg+conservative
        # FAC's linear Q penalty can be negative. GRAC's relative stopping rule
        # uses the nonnegative TD+anchor objective, not that signed extra term.
        return loss, (dict(critic_loss=loss, td_loss=td, regularization=reg,
                          conservative_penalty=conservative, stopping_loss=td+reg,
                          q_mean=q.mean()), new_stats)

    values = {k: network.params[k] for k in network.value_keys}
    state = network.critic_opt_state
    stats = network.batch_stats
    _, (empty_info, _) = critic_loss(values, stats)
    initial = empty_info['stopping_loss']

    def step(carry):
        values, state, stats, count, _, _ = carry
        (_, (info, next_stats)), grads = jax.value_and_grad(critic_loss, has_aux=True)(values, stats)
        updates, state = network.tx.update(grads, state, values)
        values = optax.apply_updates(values, updates)
        _, (after, _) = critic_loss(values, next_stats)
        loss = after['stopping_loss']
        return values, state, next_stats, count+1, loss, info

    carry = (values, state, stats, jnp.array(0), initial, empty_info)
    maximum = settings['self_regularized_steps'] if settings['mode'] == 'self_regularized' else 1
    # Always take two steps for GRAC, so the anchored regularizer can act.
    def keep(c):
        return (c[3] < maximum) & ((c[3] < (2 if maximum > 1 else 1)) | (c[4] >= settings['self_regularized_alpha']*initial))
    values, critic_state, stats, count, _, info = jax.lax.while_loop(keep, step, carry)

    actors = {k: network.params[k] for k in network.actor_keys}
    def actor_loss(params):
        full = {**network.params, **params}
        if rql:
            _, metrics = agent.total_loss(batch, full, rng)
            loss = metrics['actor_loss']+cfg['alpha']*metrics['bc_loss']
            return loss, {k: metrics[k] for k in ('actor_loss', 'bc_loss')}
        return agent.actor_loss(batch, full, actor_rng)
    (_, actor_info), grads = jax.value_and_grad(actor_loss, has_aux=True)(actors)
    changes, actor_state = network.tx.update(grads, network.actor_opt_state, actors)
    params = {**network.params, **values, **optax.apply_updates(actors, changes)}
    # Preserve each source actor EMA and its pre-update parameter convention.
    for key in params:
        if key.startswith('modules_target_'):
            online = key.replace('modules_target_', 'modules_')
            rate = 1-cfg['ema'] if rql else cfg['tau']
            source = network.params[online]
            if method == 'shourcut' and key == 'modules_target_actor_flow':
                rate = 1-cfg['actor_ema']
                source = params[online]
            params[key] = jax.tree_util.tree_map(lambda p, t: rate*p+(1-rate)*t, source, network.params[key])
    reference = network.reference_params
    if settings['mode'] == 'functional_regularized':
        reference = jax.tree_util.tree_map(lambda p, r: jnp.where(network.step % settings['reference_period'] == 0, p, r), values, reference)
    network = network.replace(step=network.step+1, params=params, batch_stats=stats,
        reference_params=reference, critic_opt_state=critic_state, actor_opt_state=actor_state)
    metrics = {f'critic/{k}': v for k, v in info.items()}
    metrics.update({f'actor/{k}': v for k, v in actor_info.items()})
    metrics['target_learning/critic_steps'] = count
    return _replace_network(agent, network, rng=new_rng), metrics
