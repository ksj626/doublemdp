"""Optional value-target experiments shared by IQL, IDQL and ReBRAC.

The source learners are left intact.  These small adapters preserve their
policy losses and sampling, while making the value update explicit.  IQL's
bootstrap is a Q -> expectile V -> Q system: its adaptations regularize both
value functions, rather than silently replacing V by a sampled policy Q.
"""
from functools import partial

import flax
import jax
import jax.numpy as jnp
import optax

from doublemdp.agents.common.target_learning import options


class VariantModel(flax.struct.PyTreeNode):
    """One trainable model, optional function anchor, and normalization state."""
    step: object
    params: object
    opt_state: object
    batch_stats: object
    reference_params: object
    reference_stats: object
    apply_fn: object = flax.struct.field(pytree_node=False)
    tx: object = flax.struct.field(pytree_node=False)
    normalized: bool = flax.struct.field(pytree_node=False, default=False)

    @classmethod
    def create(cls, definition, params, tx, *, batch_stats=None, reference=False):
        return cls(jnp.asarray(0), params, tx.init(params), batch_stats,
                   params if reference else None, batch_stats if reference else None,
                   definition, tx, batch_stats is not None)

    def predict(self, *inputs, params=None, reference=False):
        params = (self.reference_params if reference else self.params) if params is None else params
        variables = {'params': params}
        if self.normalized:
            variables['batch_stats'] = self.reference_stats if reference else self.batch_stats
            return self.apply_fn.apply(variables, *inputs, training=False)
        return self.apply_fn.apply(variables, *inputs)

    def __call__(self, *inputs):
        return self.predict(*inputs)

    def apply(self, variables, *inputs, **kwargs):
        if self.normalized:
            variables = dict(variables, batch_stats=self.batch_stats)
            kwargs.setdefault('training', False)
        return self.apply_fn.apply(variables, *inputs, **kwargs)

    def paired(self, inputs, next_inputs, params):
        joined = tuple(jnp.concatenate((x, y), axis=0) for x, y in zip(inputs, next_inputs))
        if self.normalized:
            outputs, state = self.apply_fn.apply(
                {'params': params, 'batch_stats': self.batch_stats}, *joined,
                training=True, mutable=['batch_stats'])
            stats = state['batch_stats']
        else:
            outputs = self.predict(*joined, params=params)
            stats = self.batch_stats
        outputs = jnp.asarray(outputs)
        # State values have shape [B]; critic ensembles have [E,B].
        return jnp.split(outputs, 2, axis=-1), stats

    def apply_gradients(self, *, grads, batch_stats=None):
        updates, opt_state = self.tx.update(grads, self.opt_state, self.params)
        return self.replace(step=self.step + 1,
                            params=optax.apply_updates(self.params, updates),
                            opt_state=opt_state,
                            batch_stats=self.batch_stats if batch_stats is None else batch_stats)

    def refresh_reference(self, outer_step, period):
        if self.reference_params is None:
            return self
        refresh = (outer_step + 1) % period == 0
        params = jax.tree_util.tree_map(lambda p, old: jnp.where(refresh, p, old),
                                        self.params, self.reference_params)
        stats = jax.tree_util.tree_map(lambda p, old: jnp.where(refresh, p, old),
                                       self.batch_stats, self.reference_stats)
        return self.replace(reference_params=params, reference_stats=stats)


def convert_model(definition, params, tx, config, key, inputs, hidden_dims, heads):
    """Keep native weights for nonnormalizing variants; CrossQ has its own head."""
    cfg = options(config)
    stats = None
    if cfg['mode'] == 'crossq':
        from doublemdp.agents.common.target_jax import CrossQCritic
        from doublemdp.agents.simple._image import with_encoder
        definition = CrossQCritic(
            hidden_dims=tuple(hidden_dims), num_ensembles=heads,
            momentum=cfg['normalization_momentum'], epsilon=cfg['normalization_epsilon'],
            warmup=cfg['normalization_warmup'])
        definition = with_encoder(definition, config.get('image_encoder'))
        if heads == 1:
            definition = ScalarValue(definition)
        variables = definition.init(key, *inputs, training=False)
        params, stats = variables['params'], variables['batch_stats']
    return VariantModel.create(definition, params, tx, batch_stats=stats,
                               reference=cfg['mode'] == 'functional_regularized')


class ScalarValue(flax.linen.Module):
    base: object

    @flax.linen.compact
    def __call__(self, *inputs, training=False):
        return self.base(*inputs, training=training)[0]


def _mse(x):
    return jnp.mean(jnp.square(x))


def _expectile(delta, tau):
    return jnp.mean(jnp.where(delta > 0, tau, 1 - tau) * jnp.square(delta))


@partial(jax.jit, static_argnames=('config', 'q_scale'))
def update_iql_values(critic, value, batch, next_actions, *, config, q_scale=1., outer_step=0):
    """IQL adaptation retaining expectile V and its Q -> V -> Q dependency."""
    cfg = dict(config)
    mode = cfg['mode']
    obs, actions, nxt = batch['observations'], batch['actions'], batch['next_observations']
    current_inputs, next_inputs = (obs, actions), (nxt, next_actions)
    frozen_q = jax.lax.stop_gradient(jnp.asarray(critic.predict(*current_inputs)))
    frozen_vnext = jax.lax.stop_gradient(value.predict(nxt))
    v_target = frozen_q.min(axis=0)
    steps = cfg['self_regularized_steps'] if mode == 'self_regularized' else 1

    def one_step(carry):
        q_model, v_model, _, first, _, count = carry

        def v_loss(params):
            if mode == 'crossq':
                (v, vnext), stats = v_model.paired((obs,), (nxt,), params)
            else:
                v = v_model.predict(obs, params=params)
                vnext = v_model.predict(nxt, params=params)
                stats = v_model.batch_stats
            regularizer = jnp.asarray(0.)
            if mode == 'self_regularized':
                regularizer = cfg['self_regularized_weight'] * _mse(vnext - frozen_vnext)
            elif mode == 'functional_regularized':
                regularizer = cfg['kappa'] * _mse(v - v_model.predict(obs, reference=True))
            loss = _expectile(v_target - v, cfg['expectile'])
            return loss + regularizer, (loss, regularizer, v.mean(), stats)

        (v_total, (v_loss_value, v_reg, v_mean, stats)), grad = jax.value_and_grad(v_loss, has_aux=True)(v_model.params)
        new_value = v_model.apply_gradients(grads=grad, batch_stats=stats)
        if mode == 'self_regularized':
            next_v = frozen_vnext
        elif mode == 'crossq':
            (_, next_v), _ = new_value.paired((obs,), (nxt,), new_value.params)
        else:
            next_v = new_value.predict(nxt)
        target = jax.lax.stop_gradient(batch['rewards'] + cfg['discount'] * batch['masks'] * next_v)

        def q_loss(params):
            if mode == 'crossq':
                (q, _), q_stats = q_model.paired(current_inputs, next_inputs, params)
            else:
                q = jnp.asarray(q_model.predict(*current_inputs, params=params))
                q_stats = q_model.batch_stats
            regularizer = jnp.asarray(0.)
            if mode == 'self_regularized':
                # Q(s,a) is the bootstrap input of the expectile-V loss.
                regularizer = cfg['self_regularized_weight'] * _mse(q - frozen_q)
            elif mode == 'functional_regularized':
                regularizer = cfg['kappa'] * _mse(q - jnp.asarray(q_model.predict(*current_inputs, reference=True)))
            td = _mse(q - target)
            return q_scale * (td + regularizer), (q_scale * td, q_scale * regularizer, q.mean(), q_stats)

        (q_total, (q_td, q_reg, q_mean, q_stats)), grad = jax.value_and_grad(q_loss, has_aux=True)(q_model.params)
        new_critic = q_model.apply_gradients(grads=grad, batch_stats=q_stats)
        total = v_total + q_total
        first = jnp.where(count == 0, total, first)
        after = v_loss(new_value.params)[0] + q_loss(new_critic.params)[0] if mode == 'self_regularized' else total
        active = (count < 1) | (after >= cfg['self_regularized_alpha'] * first)
        metrics = jnp.array([q_td, v_loss_value, q_mean, v_mean, q_reg + v_reg])
        return new_critic, new_value, active, first, metrics, count + 1

    initial = (critic, value, jnp.asarray(True), jnp.asarray(0.), jnp.zeros(5), jnp.asarray(0))
    result = jax.lax.fori_loop(0, steps, lambda _, c: jax.lax.cond(c[2], one_step, lambda x: x, c), initial)
    critic, value, _, _, metrics, count = result
    critic = critic.refresh_reference(outer_step, cfg['reference_period'])
    value = value.refresh_reference(outer_step, cfg['reference_period'])
    return critic, value, dict(critic_loss=metrics[0], value_loss=metrics[1], q=metrics[2], v=metrics[3],
                               target_regularizer=metrics[4], critic_inner_steps=count)


@partial(jax.jit, static_argnames=('config', 'full'))
def update_rebrac(rng, actor, critic, batch, *, config, full, outer_step=0):
    cfg = dict(config)
    rng, actions_key = jax.random.split(rng)
    next_actions = actor.apply_fn(actor.target_params, batch['next_states'])
    noise = jnp.clip(jax.random.normal(actions_key, next_actions.shape) * cfg['policy_noise'],
                     -cfg['noise_clip'], cfg['noise_clip'])
    next_actions = jnp.clip(next_actions + noise, -1, 1)
    bc_penalty = ((next_actions - batch['next_actions']) ** 2).sum(-1)
    current_inputs = (batch['states'], batch['actions'])
    next_inputs = (batch['next_states'], next_actions)
    frozen_next = jax.lax.stop_gradient(jnp.asarray(critic.predict(*next_inputs)))
    steps = cfg['self_regularized_steps'] if cfg['mode'] == 'self_regularized' else 1

    def one_step(carry):
        model, _, first, _, count = carry

        def loss_fn(params):
            if cfg['mode'] == 'crossq':
                (q, next_qs), stats = model.paired(current_inputs, next_inputs, params)
            else:
                q = jnp.asarray(model.predict(*current_inputs, params=params))
                next_qs = frozen_next
                stats = model.batch_stats
            next_q = next_qs.min(0) - cfg['critic_bc_coef'] * bc_penalty
            target = jax.lax.stop_gradient(batch['rewards'] + (1 - batch['dones']) * cfg['gamma'] * next_q)
            regularizer = jnp.asarray(0.)
            if cfg['mode'] == 'self_regularized':
                regularizer = cfg['self_regularized_weight'] * jnp.square(
                    jnp.asarray(model.predict(*next_inputs, params=params)) - frozen_next).mean(1).sum()
            elif cfg['mode'] == 'functional_regularized':
                anchor = jnp.asarray(model.predict(*current_inputs, reference=True))
                regularizer = cfg['kappa'] * jnp.square(q - anchor).mean(1).sum()
            td = jnp.square(q - target[None]).mean(1).sum()
            return td + regularizer, (td, regularizer, q.min(0).mean(), stats)

        (loss, (td, reg, q_min, stats)), grad = jax.value_and_grad(loss_fn, has_aux=True)(model.params)
        model = model.apply_gradients(grads=grad, batch_stats=stats)
        first = jnp.where(count == 0, loss, first)
        after = loss_fn(model.params)[0] if cfg['mode'] == 'self_regularized' else loss
        active = (count < 1) | (after >= cfg['self_regularized_alpha'] * first)
        return model, active, first, jnp.array([td, reg, q_min]), count + 1

    initial = (critic, jnp.asarray(True), jnp.asarray(0.), jnp.zeros(3), jnp.asarray(0))
    critic, _, _, values, count = jax.lax.fori_loop(
        0, steps, lambda _, c: jax.lax.cond(c[1], one_step, lambda x: x, c), initial)
    info = dict(critic_loss=values[0], target_regularizer=values[1], q_min=values[2], critic_inner_steps=count)
    if full:
        rng, random_action_key = jax.random.split(rng)

        def actor_loss_fn(params):
            actions = actor.apply_fn(params, batch['states'])
            penalty = jnp.square(actions - batch['actions']).sum(-1)
            q = critic.predict(batch['states'], actions).min(0)
            scale = jax.lax.stop_gradient(1 / jnp.abs(q).mean()) if cfg['normalize_q'] else 1.
            loss = (cfg['actor_bc_coef'] * penalty - scale * q).mean()
            random_actions = jax.random.uniform(random_action_key, batch['actions'].shape, minval=-1., maxval=1.)
            return loss, dict(actor_loss=loss, bc_mse_policy=penalty.mean(),
                              bc_mse_random=jnp.square(random_actions - batch['actions']).sum(-1).mean(),
                              action_mse=jnp.square(actions - batch['actions']).mean())

        grad, actor_info = jax.grad(actor_loss_fn, has_aux=True)(actor.params)
        new_actor = actor.apply_gradients(grads=grad)
        actor = new_actor.replace(target_params=optax.incremental_update(actor.params, actor.target_params, cfg['tau']))
        info.update(actor_info)
    critic = critic.refresh_reference(outer_step, cfg['reference_period'])
    return rng, actor, critic, info
