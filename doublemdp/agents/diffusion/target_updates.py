"""Shared optional target losses for DAC and BDPO, outside native kernels."""
from functools import partial
import flax
import flax.linen as nn
from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
import optax
from doublemdp.agents.common.target_jax import CrossQCritic


class NormalizedModel(flax.struct.PyTreeNode):
    """Small Model-compatible critic with separate optimizer and BN state."""
    state: object
    batch_stats: object
    trailing_one: bool = flax.struct.field(pytree_node=False, default=False)

    @classmethod
    def create(cls, module, rng, inputs, optimizer, clip_grad_norm=None, trailing_one=False):
        variables = module.init(rng, *inputs)
        if clip_grad_norm:
            optimizer = optax.chain(optax.clip_by_global_norm(clip_grad_norm), optimizer)
        return cls(TrainState.create(apply_fn=module.apply, params=variables['params'], tx=optimizer),
                   variables['batch_stats'], trailing_one)

    @property
    def params(self):
        return self.state.params

    def _output(self, output):
        return output[..., None] if self.trailing_one else output

    def __call__(self, *args, **kwargs):
        return self.apply(self.params, *args, **kwargs)

    def apply(self, params, *args, **kwargs):
        params = params.get('params', params)
        return self._output(self.state.apply_fn({'params': params, 'batch_stats': self.batch_stats}, *args, **kwargs))

    def apply_train(self, params, *args):
        out, state = self.state.apply_fn({'params': params, 'batch_stats': self.batch_stats}, *args,
                                        training=True, mutable=['batch_stats'])
        return self._output(out), state['batch_stats']

    def apply_gradient(self, loss_fn):
        (_, info), grads = jax.value_and_grad(loss_fn, has_aux=True)(self.params)
        info = dict(info)
        stats = info.pop('_batch_stats', self.batch_stats)
        return self.replace(state=self.state.apply_gradients(grads=grads), batch_stats=stats), info


def mish(x):
    return x * jnp.tanh(nn.softplus(x))


def normalized_module(hidden_dims, ensembles, cfg, encoder=None):
    return CrossQCritic(tuple(hidden_dims), num_ensembles=ensembles, encoder=encoder,
        momentum=cfg['normalization_momentum'], epsilon=cfg['normalization_epsilon'],
        warmup=cfg['normalization_warmup'], activation=mish)



class _TimeHead(nn.Module):
    critic: object
    time_dim: int

    @nn.compact
    def __call__(self, obs, actions, times, training=False):
        from doublemdp.agents.diffusion.bdpo.networks import PositionalEmbedding, MLP
        embedded = PositionalEmbedding(output_dim=self.time_dim)(times)
        embedded = MLP(hidden_dims=(self.time_dim * 2, self.time_dim), activation=mish)(embedded)
        return self.critic(obs, actions, embedded, training=training)[0]


class NormalizedTimeCritic(nn.Module):
    critic: object
    ensembles: int
    time_dim: int
    encoder: object = None

    @nn.compact
    def __call__(self, obs, actions, times, training=False):
        if self.encoder is not None:
            obs = self.encoder(obs)
        heads = nn.vmap(_TimeHead, variable_axes={'params': 0, 'batch_stats': 0},
            split_rngs={'params': True}, in_axes=(None, None, None, None),
            out_axes=0, axis_size=self.ensembles)
        return heads(self.critic, self.time_dim)(obs, actions, times, training)

def evaluate(model, params, inputs):
    # DAC's Model params already contain the collection; BDPO's do not.
    variables = params if 'params' in params else {'params': params}
    return model.apply(variables, *inputs)


def optimize(model, objective, cfg):
    """GRAC holds the sampled target and anchors fixed across its inner solve."""
    initial, info = objective(model.params)
    if cfg['mode'] != 'self_regularized':
        model, info = model.apply_gradient(objective)
        return model, dict(info, **{'target_learning/critic_steps': jnp.array(1)})
    # Identical metric structure is needed by lax.while_loop.
    limit = cfg['self_regularized_steps']
    threshold = cfg['self_regularized_alpha'] * initial
    def condition(carry):
        _, iteration, loss, _ = carry
        return (iteration < limit) & ((iteration < 2) | (loss >= threshold))
    def body(carry):
        current, iteration, _, _ = carry
        current, metrics = current.apply_gradient(objective)
        loss, _ = objective(current.params)
        return current, iteration + 1, loss, metrics
    model, steps, _, info = jax.lax.while_loop(condition, body, (model, jnp.array(0), initial, info))
    return model, dict(info, **{'target_learning/critic_steps': steps})


def reference_update(model, reference, cfg, step):
    if cfg['mode'] != 'functional_regularized':
        return model
    copied = reference.replace(state=reference.state.replace(params=model.params)) if hasattr(reference, 'state') else reference.replace(params=model.params)
    return jax.lax.cond((step + 1) % cfg['reference_period'] == 0, lambda _: copied, lambda _: reference, None)


def regularizer(model, params, current, reference, future_inputs, frozen_next, cfg):
    if cfg['mode'] == 'functional_regularized':
        return cfg['kappa'] * jnp.mean(jnp.square(current - reference))
    if cfg['mode'] == 'self_regularized':
        future = evaluate(model, params, future_inputs)
        return cfg['self_regularized_weight'] * jnp.mean(jnp.square(future - frozen_next))
    return jnp.array(0.)


@partial(jax.jit, static_argnames=('act_dim', 'discount', 'action_decoder', 'rho', 'temperature',
                                    'num_samples', 'clip_sampler', 'q_tar', 'maxQ', 'target_options'))
def update_dac(rng, critic, reference, actor, act_dim, discount, action_decoder,
               rho, temperature, num_samples, clip_sampler, batch, q_tar, maxQ, target_options, step):
    cfg = dict(target_options)
    b = len(batch.actions)
    next_obs = batch.next_observations.repeat(num_samples, axis=0)
    rng, key = jax.random.split(rng)
    prior = jax.random.normal(key, (b * num_samples, act_dim))
    next_actions, rng = action_decoder(rng, actor.apply, actor.params, next_obs, prior, temperature, clip_sampler)
    next_actions = jax.lax.stop_gradient(next_actions)
    future_inputs = (next_obs, next_actions)
    frozen_next = jax.lax.stop_gradient(critic(*future_inputs))
    anchor = jax.lax.stop_gradient(reference(batch.observations, batch.actions)) if cfg['mode'] == 'functional_regularized' else None

    def reduce(values):
        values = values.reshape(-1, b, num_samples)
        values = values.max(-1) if maxQ else values.mean(-1)
        if q_tar == 'min': return values.min(0)
        if q_tar == 'convex': return rho * values.min(0) + (1 - rho) * values.max(0)
        if q_tar == 'lcb': return values.mean(0) - rho * values.std(0)
        if q_tar == 'rand_convex':
            weights = jax.random.uniform(jax.random.split(key)[0], values.shape)
            weights /= weights.sum(0, keepdims=True) + 1e-6
            return (weights * values).sum(0)
        raise ValueError(q_tar)
    fixed_target = jax.lax.stop_gradient(batch.rewards + discount * batch.masks * reduce(frozen_next))

    def objective(params):
        stats = None
        if cfg['mode'] == 'crossq':
            inputs = (jnp.concatenate([batch.observations.repeat(num_samples, 0), next_obs]),
                      jnp.concatenate([batch.actions.repeat(num_samples, 0), next_actions]))
            joint, stats = critic.apply_train(params, *inputs)
            current = joint[:, :b * num_samples].reshape(-1, b, num_samples).mean(-1)
            future = joint[:, b * num_samples:]
            target = jax.lax.stop_gradient(batch.rewards + discount * batch.masks * reduce(future))
        else:
            current = evaluate(critic, params, (batch.observations, batch.actions))
            target = fixed_target
        penalty = regularizer(critic, params, current, anchor, future_inputs, frozen_next, cfg)
        loss = jnp.mean(jnp.square(current - target)) + penalty
        info = dict(critic_loss=loss, qs=current.mean(), qs_std=current.std(0).mean(), **{'target_learning/regularizer': penalty})
        if stats is not None: info['_batch_stats'] = stats
        return loss, info
    critic, info = optimize(critic, objective, cfg)
    reference = reference_update(critic, reference, cfg, step)
    return rng, critic, reference, info


@partial(jax.jit, static_argnames=('T', 'discount', 'eta', 'rho', 'num_q_samples',
                                   'q_target', 'maxQ', 'solver', 'target_options'))
def update_bdpo(rng, q0, q0_reference, vt, vt_reference, actor_target, behavior_target,
                batch, T, discount, eta, rho, num_q_samples, q_target, maxQ, solver,
                target_options, step):
    from doublemdp.agents.diffusion.bdpo.agent import get_target, get_penalty
    cfg = dict(target_options)
    b, a, n = batch.action.shape[0], batch.action.shape[-1], num_q_samples
    alphas, products, betas = actor_target.alphas, actor_target.alpha_hats, actor_target.betas
    rng, x_key = jax.random.split(rng)
    next_obs = batch.next_obs[:, None, :].repeat(n, axis=1)
    xT = jax.random.normal(x_key, (*next_obs.shape[:-1], a))
    rng, next_action, history = actor_target.sample(rng, xT, next_obs, training=False, solver=solver)
    next_action = jax.lax.stop_gradient(next_action)
    q_inputs = (next_obs, next_action)
    q_next = jax.lax.stop_gradient(q0(*q_inputs))
    reduction_rng = rng
    rng, next_value = get_target(rng, q_next, maxQ, q_target, rho)
    xt_all, actor_eps = history
    time_all = jnp.arange(T, 0, -1).repeat(b*n).reshape(T, b, n, 1)
    behavior_eps = behavior_target(xt_all, time_all, next_obs[None].repeat(T, axis=0))
    q_penalty = get_penalty(actor_eps, behavior_eps, time_all, T, alphas, products, betas)
    q_penalty = q_penalty.sum(0).mean(-2).sum(-1, keepdims=True)
    q_target_value = jax.lax.stop_gradient(batch.reward + discount*(1-batch.terminal)*(next_value - eta*q_penalty))

    obs_repeat = batch.obs[:, None, :].repeat(n, axis=1)
    rng, next_xt, xt, next_t, t, history = actor_target.onestep_sample(
        rng, batch.action, batch.obs, training=False, num_samples=n, solver=solver, sample_xt=True, t=None)
    next_xt, xt = jax.lax.stop_gradient(next_xt), jax.lax.stop_gradient(xt)
    v_inputs = (obs_repeat, next_xt, next_t)
    v_next = jax.lax.stop_gradient(vt(*v_inputs))
    vt_reduce_rng = rng
    rng, continuation = get_target(rng, v_next, False, q_target, rho)
    rng, endpoint = get_target(rng, q0(obs_repeat, next_xt), False, q_target, rho)
    actor_eps = history
    behavior_eps = behavior_target(xt, t, batch.obs)
    v_penalty = get_penalty(actor_eps, behavior_eps, t, T, alphas, products, betas).sum(-1, keepdims=True)
    v_target_value = jax.lax.stop_gradient((t != 1)*continuation + (t == 1)*endpoint - eta*v_penalty)
    q_anchor = jax.lax.stop_gradient(q0_reference(batch.obs, batch.action)) if cfg['mode'] == 'functional_regularized' else None
    v_anchor = jax.lax.stop_gradient(vt_reference(batch.obs, xt, t)) if cfg['mode'] == 'functional_regularized' else None

    def q_objective(params, *unused):
        stats = None
        if cfg['mode'] == 'crossq':
            inputs = tuple(jnp.concatenate([current.repeat(n, axis=0), future.reshape(b*n, -1)])
                           for current, future in zip((batch.obs, batch.action), q_inputs))
            joint, stats = q0.apply_train(params, *inputs)
            current = joint[:, :b*n].reshape(-1, b, n, 1).mean(2)
            _, value = get_target(reduction_rng, joint[:, b*n:].reshape(-1, b, n, 1), maxQ, q_target, rho)
            target = jax.lax.stop_gradient(batch.reward + discount*(1-batch.terminal)*(value - eta*q_penalty))
        else:
            current = evaluate(q0, params, (batch.obs, batch.action))
            target = q_target_value
        penalty = regularizer(q0, params, current, q_anchor, q_inputs, q_next, cfg)
        loss = jnp.square(current-target[None]).mean() + penalty
        info = {'loss/q0_loss':loss, 'misc/q0_mean':current.mean(), 'misc/q0_penalty':q_penalty.mean(),
                'misc/reward':batch.reward.mean(), 'target_learning/q0_regularizer':penalty}
        if stats is not None: info['_batch_stats'] = stats
        return loss, info

    def v_objective(params, *unused):
        stats = None
        if cfg['mode'] == 'crossq':
            inputs = tuple(jnp.concatenate([current.repeat(n, axis=0), future.reshape(b*n, -1)])
                           for current, future in zip((batch.obs, xt, t), v_inputs))
            joint, stats = vt.apply_train(params, *inputs)
            current = joint[:, :b*n].reshape(-1, b, n, 1).mean(2)
            _, value = get_target(vt_reduce_rng, joint[:, b*n:].reshape(-1, b, n, 1), False, q_target, rho)
            target = jax.lax.stop_gradient((t != 1)*value + (t == 1)*endpoint - eta*v_penalty)
        else:
            current = evaluate(vt, params, (batch.obs, xt, t))
            target = v_target_value
        penalty = regularizer(vt, params, current, v_anchor, v_inputs, v_next, cfg)
        loss = jnp.square(current-target[None]).mean() + penalty
        info = {'loss/vt_loss':loss, 'misc/vt_mean':current.mean(), 'misc/vt_std':current.std(0).mean(),
                'misc/vt_penalty':v_penalty.mean(), 'target_learning/vt_regularizer':penalty}
        if stats is not None: info['_batch_stats'] = stats
        return loss, info

    new_q, q_info = optimize(q0, q_objective, cfg)
    new_v, v_info = optimize(vt, v_objective, cfg)
    q_ref = reference_update(new_q, q0_reference, cfg, step)
    v_ref = reference_update(new_v, vt_reference, cfg, step)
    q_steps, v_steps = q_info.pop('target_learning/critic_steps'), v_info.pop('target_learning/critic_steps')
    return rng, new_q, q_ref, new_v, v_ref, {**q_info, **v_info,
        'target_learning/critic_steps': q_steps, 'target_learning/inner_value_steps': v_steps}
