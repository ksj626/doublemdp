"""A. Clean Q regression, intermediate energy, and DMD (CE_DMD).

Six networks: clean Q, soft V, intermediate energy U(s,x,t), a frozen behavior
score, the current student's score, and the one-step actor G(s,z). Scores are
parameterized by noise prediction, S(s,x,t) = -eps_hat(s,x,t)/t, so the
denoising loss ||t*S + eps||^2 is the usual ||eps_hat - eps||^2.
"""
from typing import Any, ClassVar

import flax
import jax
import jax.numpy as jnp
import ml_collections

from ..dmd import (actor_ema_step, aggregate, deployment, descend, heads, noised, policy, policy_metrics, polyak, sample_times,
                   soft_loss, time_input, time_weight, train_state, validate, with_actor_ema)
from ..flax_utils import ModuleDict, nonpytree_field
from ..fql.networks import ActorVectorField, Value

sg = jax.lax.stop_gradient


class CEDMDAgent(flax.struct.PyTreeNode):
    rng: Any
    network: Any
    config: Any = nonpytree_field()
    GROUPS: ClassVar[dict] = dict(
        critic=('modules_critic',), value=('modules_value', 'modules_energy'),
        behavior=('modules_behavior_score',), student=('modules_student_score',), actor=('modules_actor',))

    def action_value(self, observations, actions):
        return aggregate(heads(self.network.select('critic')(observations, actions), self.config['num_qs']), self.config)

    def noise_prediction(self, name, observations, x, t, params=None):
        """Score network output as eps_hat, so S = -eps_hat/t. 'velocity' predicts v = eps - a."""
        out = self.network.select(name)(observations, x, t, params=params)
        return out if self.config['score_parameterization'] == 'epsilon' else x + (1 - t) * out

    @jax.jit
    def update(self, batch):
        cfg = self.config
        count, tau, clip = cfg['num_qs'], cfg['temperature'], cfg['exp_clip']
        rng, t_key, d_key, g_key, z_key = jax.random.split(self.rng, 5)
        obs, actions = batch['observations'], batch['actions']
        t = sample_times(t_key, len(actions), cfg)
        eps_d, eps_g, z = (jax.random.normal(key, actions.shape) for key in (d_key, g_key, z_key))
        x_d = noised(actions, eps_d, t)
        net = self.network
        y = sg(batch['rewards'] + cfg['discount'] * batch['masks'] * net.select('target_value')(batch['next_observations']))

        # 1. Clean action value: E(Q - Y)^2.
        def critic_loss(params):
            q = heads(net.select('critic')(obs, actions, params=params), count)
            loss = jnp.square(q - y).mean()
            return loss, {'critic/critic_loss': loss, 'critic/q_mean': q.mean(),
                          'critic/q_min': q.min(), 'critic/q_max': q.max()}
        net, info = descend(net, 'critic', self.GROUPS['critic'], critic_loss)

        # 2. Soft value and intermediate energy from the updated, detached Q.
        q_hat = sg(self.replace(network=net).action_value(obs, actions))

        def value_loss(params):
            v = net.select('value')(obs, params=params)
            u = heads(net.select('energy')(obs, time_input(x_d, t), params=params), count)
            value, energy = soft_loss(v, q_hat, tau, clip).mean(), soft_loss(u, q_hat, tau, clip).mean()
            return value + energy, {'value/value_loss': value, 'value/energy_loss': energy,
                                    'value/v_mean': v.mean(), 'value/u_mean': u.mean(),
                                    'value/soft_advantage': (q_hat - v).mean()}
        net, value_info = descend(net, 'value', self.GROUPS['value'], value_loss)
        info.update(value_info)

        def behavior(net):
            def loss_fn(params):
                eps_hat = self.replace(network=net).noise_prediction('behavior_score', obs, x_d, t, params)
                loss = jnp.square(eps_hat - eps_d).mean()
                return loss, {'behavior/score_loss': loss}
            net, result = descend(net, 'behavior', self.GROUPS['behavior'], loss_fn)
            return net, {**dict.fromkeys(ACTOR_METRICS, jnp.zeros(())), **result}

        def student_and_actor(net):
            # As in DMD, the student score starts from the behavior score, so g starts at grad U.
            first = net.step == cfg['behavior_pretrain_steps'] + 1
            params = net.params
            student = jax.tree_util.tree_map(lambda b, s: jnp.where(first, b, s),
                                             params['modules_behavior_score'], params['modules_student_score'])
            net = net.replace(params={**params, 'modules_student_score': student})
            x_g = sg(noised(policy(net, cfg, obs, z), eps_g, t))

            def student_loss(params):
                eps_hat = self.replace(network=net).noise_prediction('student_score', obs, x_g, t, params)
                loss = jnp.square(eps_hat - eps_g).mean()
                return loss, {'student/score_loss': loss}
            net, result = descend(net, 'student', self.GROUPS['student'], student_loss)
            # Recompute g at the same student samples with the updated U and S_xi.
            energy = jax.grad(lambda x: aggregate(heads(net.select('energy')(obs, time_input(x, t)), count), cfg).sum())(x_g)
            scores = self.replace(network=net)
            score_gap = (scores.noise_prediction('student_score', obs, x_g, t)
                         - scores.noise_prediction('behavior_score', obs, x_g, t)) / t
            direction = sg(energy + tau * score_gap)

            def actor_loss(params):
                a = policy(net, cfg, obs, z, params)
                loss = -((noised(a, eps_g, t) * direction).sum(-1) * time_weight(t, cfg)).mean()
                return loss, {'actor/actor_loss': loss, **policy_metrics(a, actions)}
            active = net.step % cfg['actor_interval'] == 0
            net, actor_info = descend(net, 'actor', self.GROUPS['actor'], actor_loss, active)
            result.update(actor_info, **{'accounting/actor_updates': active.astype(jnp.float32),
                                         'actor/energy_grad_norm': jnp.linalg.norm(energy, axis=-1).mean(),
                                         'actor/score_gap_norm': tau * jnp.linalg.norm(score_gap, axis=-1).mean(),
                                         'behavior/score_loss': jnp.zeros(())})
            return net, result

        # Pretrain the behavior score, then freeze it and train student and actor.
        pretraining = net.step <= cfg['behavior_pretrain_steps']
        net, phase_info = jax.lax.cond(pretraining, behavior, student_and_actor, net)
        info.update(phase_info)
        chosen = jnp.clip(policy(net, cfg, obs, z), -1, 1)
        info['actor/q'] = self.replace(network=net).action_value(obs, chosen).mean()
        info['accounting/behavior_updates'] = pretraining.astype(jnp.float32)
        params = actor_ema_step(polyak(net.params, 'modules_value', 'modules_target_value', cfg['tau']), cfg)
        net = net.replace(step=net.step + 1, params=params)
        return self.replace(network=net, rng=rng), info

    def deployment_trace(self, observations, key):
        return deployment(self, observations, key)

    @jax.jit
    def sample_actions(self, observations, seed=None, temperature=1.0):
        return deployment(self, observations, seed)['actions']

    @classmethod
    def create(cls, seed, ex_observations, ex_actions, config):
        cfg = dict(config)
        validate(cfg, 'ce_dmd')
        if cfg['score_parameterization'] not in ('epsilon', 'velocity'):
            raise ValueError("ce_dmd score_parameterization must be 'epsilon' or 'velocity'")
        rng, key = jax.random.split(jax.random.PRNGKey(seed))
        dim, count = ex_actions.shape[-1], cfg['num_qs']
        times = jnp.zeros_like(ex_actions[..., :1])

        def scalar(heads):
            return Value(cfg['value_hidden_dims'], cfg['layer_norm'], heads)

        def vector():
            return ActorVectorField(cfg['actor_hidden_dims'], dim, cfg['actor_layer_norm'])
        obs, act = ex_observations, ex_actions
        modules = dict(critic=scalar(count), value=scalar(1), target_value=scalar(1), energy=scalar(count),
                       behavior_score=vector(), student_score=vector(), actor=vector())
        args = dict(critic=(obs, act), value=(obs,), target_value=(obs,), energy=(obs, time_input(act, times)),
                    behavior_score=(obs, act, times), student_score=(obs, act, times), actor=(obs, act))
        if cfg['actor_ema']:
            modules, args = with_actor_ema(modules, args)
        definition = ModuleDict(modules)
        params = definition.init(key, **args)['params']
        params['modules_target_value'] = params['modules_value']
        if cfg['actor_ema']:
            params['modules_actor_ema'] = params['modules_actor']
        cfg.update(ob_dims=tuple(ex_observations.shape[1:]), action_dim=dim)
        return cls(rng, train_state(definition, params, cls.GROUPS, cfg['lr']), flax.core.freeze(cfg))


ACTOR_METRICS = ('accounting/actor_updates', 'student/score_loss', 'actor/actor_loss', 'actor/mse', 'actor/saturation',
                 'actor/energy_grad_norm', 'actor/score_gap_norm')


def get_config():
    return ml_collections.ConfigDict(dict(
        agent_name='ce_dmd', lr=3e-4, batch_size=256, actor_hidden_dims=(512,) * 4,
        value_hidden_dims=(512,) * 4, layer_norm=True, actor_layer_norm=False, discount=0.99,
        tau=0.005, num_qs=2, q_agg='mean', temperature=1.0, exp_clip=5.0, t_min=0.02, t_max=0.98,
        actor_squash='tanh', behavior_pretrain_steps=100000, actor_interval=1, actor_time_power=0.0,
        actor_ema=0.999, score_parameterization='velocity', encoder=None))
