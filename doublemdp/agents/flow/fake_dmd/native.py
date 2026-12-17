"""Basic flow-map value DMD with a score-corrected student-flow value (fake_dmd).

Time runs from Gaussian noise (t=0) to the action (t=1); x_t = t a + (1-t) eps. The behavior
velocity v_mu is fitted on logged actions alone for ``behavior_pretrain_steps`` updates.
Afterwards the fake velocity v_q (started as a copy of v_mu) tracks detached student actions
a_G = G(s,z), the clean critic Q bootstraps through the student at s', and the scalar
W_t = V_t + alpha B_t is learned along the student probability flow by one explicit midpoint step,

    Y_W = sg[ W_bar(s, x + h b, t + h) + alpha h c(mid) ],   W_bar at t=1 is Q_bar,
    c = div(v_q - v_mu) + (v_q - v_mu) . S_mu,   S_p = (t v_p - x)/(1 - t),

with b = v_q(mid, t + h/2). The one-step generator descends E[(t G + (1-t) xi) . d] with
d = sg[S_q - S_mu - grad_x W / alpha] at the same noisy point. There is no classifier, behavior
rollout or endpoint-map network; deployment is the single call clip(g(s,z,1)).

Two tuned deviations, both on by default: ``freeze_behavior=False`` keeps fitting v_mu on logged actions
after release, and ``actor_warmstart`` regresses g(s,z,1) on the K-step Euler endpoint of v_mu during
pretraining, so the student starts near mu, like the fake copy.
"""
import math
from typing import Any, ClassVar

import flax
import jax
import jax.numpy as jnp
import ml_collections

from ..dmd import descend, polyak, train_state
from ..flax_utils import ModuleDict, nonpytree_field
from ..qflow.networks import ActorVectorField, TimeConditionedCritic, Value
from ..qflow_dmd import (actor_active, actor_ema_step, aggregate, clean_critic, deployment, endpoint_metrics,
                         generator, grid_time, qflow_time_features, sg, time_critic)

METRICS = ('behavior/velocity_loss', 'fake/velocity_loss', 'critic/loss', 'critic/q_mean', 'value/loss',
           'value/label_mean', 'value/correction_mean', 'value/correction_std', 'actor/surrogate',
           'actor/score_gap_norm', 'actor/value_grad_norm', 'actor/warmstart_loss', 'accounting/behavior_updates',
           'accounting/actor_updates', 'target_learning/critic_steps', 'target_learning/inner_value_steps')


def score(velocity, x, t):
    """S_t(x) = (t v(x,t) - x)/(1 - t) for 0 < t < 1."""
    return (t * velocity - x) / (1 - t)


def midpoint_step(fake, behavior, x, t, h, probe=None):
    """One explicit midpoint step of the fake flow from t to t+h and the correction c at the midpoint.

    ``fake`` and ``behavior`` map (x, u) to row-wise velocities. ``probe`` holds Rademacher signs for
    Hutchinson's estimate of div(v_q - v_mu); without it the trace is exact (one JVP per coordinate).
    """
    mid = x + h / 2 * fake(x, t)
    u = t + h / 2

    def fields(m):
        return fake(m, u), behavior(m, u)
    if probe is None:
        def column(e):
            (b, v), (jb, jv) = jax.jvp(fields, (mid,), (jnp.broadcast_to(e, mid.shape),))
            return ((jb - jv) * e).sum(-1)
        divergence = jax.vmap(column)(jnp.eye(mid.shape[-1])).sum(0)
        b, v = fields(mid)
    else:
        (b, v), (jb, jv) = jax.jvp(fields, (mid,), (probe,))
        divergence = (probe * (jb - jv)).sum(-1)
    delta = b - v
    correction = divergence + (delta * score(v, mid, u)).sum(-1)
    return x + h * b, correction


class FakeDMDAgent(flax.struct.PyTreeNode):
    rng: Any
    network: Any
    config: Any = nonpytree_field()
    GROUPS: ClassVar[dict] = dict(behavior=('modules_behavior_velocity',), fake=('modules_fake_velocity',),
                                  value=('modules_value',), critic=('modules_critic',), actor=('modules_actor',))

    def action_value(self, observations, actions):
        return clean_critic(self.network, 'critic', self.config, observations, actions).mean(0)

    @jax.jit
    def update(self, batch):
        cfg = self.config
        steps, h, alpha = cfg['flow_steps'], 1 / cfg['flow_steps'], cfg['alpha']
        new_rng, rng = jax.random.split(self.rng)
        keys = jax.random.split(rng, 8)
        obs, actions = batch['observations'], batch['actions']
        count = actions.shape[0]

        def flow_matching(net, name, group, target, key):
            """Regress a - eps on (s, t a + (1-t) eps, t) at continuous t."""
            t_key, e_key = jax.random.split(key)
            t = jax.random.uniform(t_key, (count, 1))
            eps = jax.random.normal(e_key, target.shape)

            def loss_fn(params):
                pred = net.select(name)(obs, t * target + (1 - t) * eps, t, params=params)
                loss = jnp.square(pred - (target - eps)).mean()
                return loss, {f'{group}/velocity_loss': loss}
            return descend(net, group, self.GROUPS[group], loss_fn)

        def pretrain(net):
            net, info = flow_matching(net, 'behavior_velocity', 'behavior', actions, keys[0])
            info = {**dict.fromkeys(METRICS, jnp.zeros(())), **info, 'accounting/behavior_updates': jnp.ones(())}
            if cfg['actor_warmstart']:
                z = jax.random.normal(keys[1], actions.shape)
                x = z
                for k in range(steps):  # K Euler steps of the current v_mu, as FQL's distillation target
                    x = x + h * net.select('behavior_velocity')(obs, x, jnp.full((count, 1), k * h))
                target = sg(jnp.clip(x, -1, 1))

                def warm_loss(params):
                    raw = net.select('actor')(obs, z, jnp.ones((count, 1)), params=params)
                    loss = jnp.square(raw - target).mean()
                    return loss, {'actor/warmstart_loss': loss}
                net, warm = descend(net, 'actor', self.GROUPS['actor'], warm_loss)
                info.update(warm, **{'accounting/actor_updates': jnp.ones(())})
            return net, info

        def distill(net):
            # v_q starts as a copy of v_mu at release; its Adam state has never stepped.
            first = net.step == cfg['behavior_pretrain_steps'] + 1
            params = net.params
            fake = jax.tree_util.tree_map(lambda m, q: jnp.where(first, m, q),
                                          params['modules_behavior_velocity'], params['modules_fake_velocity'])
            net = snapshot = net.replace(params={**params, 'modules_fake_velocity': fake})

            i = jax.random.randint(keys[1], (count,), 1, steps)
            t = grid_time(i, steps)
            z, xi, z_next = (jax.random.normal(key, actions.shape) for key in keys[2:5])
            probe = None if cfg['divergence'] == 'exact' else jax.random.rademacher(keys[5], actions.shape, jnp.float32)
            a_g = sg(generator(snapshot, cfg, obs, z, jnp.full_like(i, steps)))
            x = sg(t * a_g + (1 - t) * xi)

            # 1. W on the midpoint label along the frozen fake flow; W_bar at t=1 is Q_bar of the clipped endpoint.
            def field(name):
                return lambda m, u: snapshot.select(name)(obs, m, u)
            x_next, correction = midpoint_step(field('fake_velocity'), field('behavior_velocity'), x, t, h, probe)
            final = aggregate(clean_critic(snapshot, 'target_critic', cfg, obs, jnp.clip(x_next, -1, 1)), cfg)
            inner = aggregate(time_critic(snapshot, 'target_value', cfg, obs, x_next, i + 1), cfg)
            label = sg(jnp.where(i + 1 >= steps, final, inner) + alpha * h * correction)

            def value_loss(params):
                loss = jnp.square(time_critic(net, 'value', cfg, obs, x, i, params) - label).mean()
                return loss, {'value/loss': loss}
            net, info = descend(net, 'value', self.GROUPS['value'], value_loss)

            # 2. Generator, every actor_interval-th update: d = S_q - S_mu - grad W / alpha at (x, t), snapshot nets.
            grad_w = jax.grad(lambda y: time_critic(snapshot, 'value', cfg, obs, y, i).mean(0).sum())(x)
            gap = score(snapshot.select('fake_velocity')(obs, x, t), x, t) - score(
                snapshot.select('behavior_velocity')(obs, x, t), x, t)
            direction = sg(gap - grad_w / alpha)

            def actor_loss(params):
                live = t * generator(net, cfg, obs, z, jnp.full_like(i, steps), params) + (1 - t) * xi
                loss = (live * direction).sum(-1).mean()
                return loss, {'actor/surrogate': loss}
            active = actor_active(net, cfg)
            net, actor_info = descend(net, 'actor', self.GROUPS['actor'], actor_loss, active)

            # 3. Clean TD on logged actions through the snapshot student at s', then v_q on this iteration's a_G.
            next_actions = generator(snapshot, cfg, batch['next_observations'], z_next, jnp.full_like(i, steps))
            next_q = aggregate(clean_critic(snapshot, 'target_critic', cfg, batch['next_observations'], next_actions),
                               cfg)
            target = sg(cfg['reward_scale'] * batch['rewards'] + cfg['discount'] * batch['masks'] * next_q)

            def critic_loss(params):
                q = clean_critic(net, 'critic', cfg, obs, actions, params)
                loss = jnp.square(q - target).mean()
                return loss, {'critic/loss': loss, 'critic/q_mean': q.mean()}
            net, critic_info = descend(net, 'critic', self.GROUPS['critic'], critic_loss)
            net, fake_info = flow_matching(net, 'fake_velocity', 'fake', a_g, keys[6])
            behavior_info = {'behavior/velocity_loss': jnp.zeros(()), 'accounting/behavior_updates': jnp.zeros(())}
            if not cfg['freeze_behavior']:
                net, behavior_info = flow_matching(net, 'behavior_velocity', 'behavior', actions, keys[0])
                behavior_info['accounting/behavior_updates'] = jnp.ones(())
            params = polyak(net.params, 'modules_critic', 'modules_target_critic', cfg['tau'])
            net = net.replace(params=polyak(params, 'modules_value', 'modules_target_value', cfg['tau']))
            one = jnp.ones(())
            info.update(actor_info, **critic_info, **fake_info, **behavior_info, **{
                'actor/warmstart_loss': jnp.zeros(()),
                'value/label_mean': label.mean(),
                'value/correction_mean': (alpha * h * correction).mean(),
                'value/correction_std': (alpha * h * correction).std(),
                'actor/score_gap_norm': jnp.linalg.norm(gap, axis=-1).mean(),
                'actor/value_grad_norm': jnp.linalg.norm(grad_w / alpha, axis=-1).mean(),
                'accounting/actor_updates': active.astype(jnp.float32),
                'target_learning/critic_steps': one, 'target_learning/inner_value_steps': one})
            return net, info

        net = self.network
        pretraining = net.step <= cfg['behavior_pretrain_steps']
        net, info = jax.lax.cond(pretraining, pretrain, distill, net)
        info.update(endpoint_metrics(net, cfg, obs, jax.random.normal(keys[7], actions.shape), actions))
        net = net.replace(step=net.step + 1, params=actor_ema_step(net.params, cfg))
        return self.replace(network=net, rng=new_rng), info

    def deployment_trace(self, observations, key):
        return deployment(self, observations, key)

    @jax.jit
    def sample_actions(self, observations, seed=None, temperature=1.0):
        return deployment(self, observations, seed)['actions']

    @classmethod
    def create(cls, seed, ex_observations, ex_actions, config):
        cfg = dict(config)
        validate(cfg)
        rng, key = jax.random.split(jax.random.PRNGKey(seed))
        dim, count = ex_actions.shape[-1], cfg['num_qs']
        obs, act = ex_observations, ex_actions
        times = jnp.zeros_like(act[..., :1])
        features = qflow_time_features(times, cfg)

        def vector():
            return ActorVectorField(cfg['actor_hidden_dims'], dim, cfg['actor_layer_norm'])

        def time_value():
            return TimeConditionedCritic(cfg['value_hidden_dims'], cfg['layer_norm'], count)
        modules = dict(critic=Value(cfg['value_hidden_dims'], cfg['layer_norm'], count),
                       target_critic=Value(cfg['value_hidden_dims'], cfg['layer_norm'], count),
                       value=time_value(), target_value=time_value(), actor=vector(),
                       behavior_velocity=vector(), fake_velocity=vector())
        args = dict(critic=(obs, act), target_critic=(obs, act), value=(obs, act, features),
                    target_value=(obs, act, features), actor=(obs, act, times), behavior_velocity=(obs, act, times),
                    fake_velocity=(obs, act, times))
        if cfg['actor_ema']:
            modules['actor_ema'], args['actor_ema'] = modules['actor'], args['actor']
        definition = ModuleDict(modules)
        params = definition.init(key, **args)['params']
        params['modules_target_critic'] = params['modules_critic']
        params['modules_target_value'] = params['modules_value']
        if cfg['actor_ema']:
            params['modules_actor_ema'] = params['modules_actor']
        cfg.update(ob_dims=tuple(ex_observations.shape[1:]), action_dim=dim)
        return cls(rng, train_state(definition, params, cls.GROUPS, cfg['lr']), flax.core.freeze(cfg))


def validate(config):
    """Raise before any parameter exists."""
    if config.get('target_learning', {}).get('mode', 'native') != 'native':
        raise ValueError('fake_dmd defines its own value objectives; target_learning.mode must be native')
    if config.get('encoder') is not None:
        raise ValueError('fake_dmd has no native encoder; image inputs use the explicit per-network CNN port')
    for key in ('lr', 'alpha'):
        if not math.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f'fake_dmd {key} must be finite and positive')
    for key, low in (('flow_steps', 2), ('num_qs', 1), ('actor_interval', 1), ('behavior_pretrain_steps', 1)):
        if type(config[key]) is not int or config[key] < low:
            raise ValueError(f'fake_dmd {key} must be an integer >= {low}')
    if type(config['time_embed_dim']) is not int or config['time_embed_dim'] < 2 or config['time_embed_dim'] % 2:
        raise ValueError('fake_dmd time_embed_dim must be a positive even integer')
    if any(type(config[key]) is not bool for key in ('freeze_behavior', 'actor_warmstart')):
        raise ValueError('fake_dmd freeze_behavior and actor_warmstart must be booleans')
    if type(config['use_time_embed']) is not bool or config['divergence'] not in ('hutchinson', 'exact'):
        raise ValueError("fake_dmd needs a boolean use_time_embed and divergence 'hutchinson' or 'exact'")
    if config['q_agg'] not in ('mean', 'min'):
        raise ValueError("fake_dmd q_agg must be 'mean' or 'min'")
    if not 0 < config['tau'] <= 1 or not 0 <= config['actor_ema'] < 1:
        raise ValueError('fake_dmd needs tau in (0, 1] and actor_ema in [0, 1)')


def get_config():
    return ml_collections.ConfigDict(dict(
        lr=3e-4, batch_size=256, actor_hidden_dims=(512,) * 4, value_hidden_dims=(512,) * 4, layer_norm=True,
        actor_layer_norm=False, discount=0.99, tau=0.005, num_qs=2, q_agg='mean', flow_steps=10, reward_scale=1.0,
        use_time_embed=True, time_embed_dim=16, alpha=1.0, actor_interval=2, actor_ema=0.0,
        behavior_pretrain_steps=100000, divergence='hutchinson', freeze_behavior=False, actor_warmstart=True,
        encoder=None, agent_name='fake_dmd'))
