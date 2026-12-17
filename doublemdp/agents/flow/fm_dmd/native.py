"""01. Flow-map value DMD baseline (fm_dmd).

The repository's two-critic Q-Flow kernel trains the multi-step teacher unchanged
(``qflow_teacher_step``): Q on the Bellman target through the K-step teacher rollout at s', the
time-conditioned U on the target Q of the remaining rollout, and the velocity on
a - eps + grad U / lambda. A separate endpoint generator G(s,z)=clip(g(s,z,1)) is distilled by DMD
at interior noise levels toward the proxy teacher p_i ~ mu_i e^{U_i/alpha}, whose score is
S_mu + grad U_i / alpha. The behavior noise predictor n_mu is fitted first and frozen
(``behavior_pretrain_steps``); the student predictor n_q starts from it.
"""
from typing import Any, ClassVar

import flax
import jax
import jax.numpy as jnp
import ml_collections

from ..dmd import descend, train_state
from ..flax_utils import ModuleDict, nonpytree_field
from ..qflow.networks import ActorVectorField, TimeConditionedCritic, Value
from ..qflow_dmd import (COMMON, actor_active, actor_ema_step, clean_critic, conditioning, deployment,
                         endpoint_metrics, generator, grid_time, proxy_direction, qflow_teacher_step,
                         qflow_time_features, sg, time_critic, validate)

STUDENT_METRICS = ('student/score_loss', 'actor/surrogate', 'actor/value_grad_norm', 'actor/score_gap_norm')


class FMDMDAgent(flax.struct.PyTreeNode):
    rng: Any
    network: Any
    config: Any = nonpytree_field()
    GROUPS: ClassVar[dict] = dict(teacher=('modules_critic', 'modules_tc_critic', 'modules_actor_bc_flow'),
                                  behavior=('modules_behavior_score',), student=('modules_student_score',),
                                  actor=('modules_actor',))

    def action_value(self, observations, actions):
        return clean_critic(self.network, 'critic', self.config, observations, actions).mean(0)

    @jax.jit
    def update(self, batch):
        cfg = self.config
        steps = cfg['flow_steps']
        new_rng, rng = jax.random.split(self.rng)
        rng, actor_rng, critic_rng = jax.random.split(rng, 3)  # Q-Flow's own split for its losses
        keys = jax.random.split(rng, 5)
        obs, actions = batch['observations'], batch['actions']
        count = actions.shape[0]
        snapshot = net = self.network

        # 1. Q-Flow's teacher learner: Q, U and the velocity from the pre-update snapshot, then targets.
        net, info = qflow_teacher_step(net, self.GROUPS, cfg, batch, critic_rng, actor_rng)

        # 2. Interior noise levels i in 1..K-1; data at t=1: y = t_i x + (1-t_i) xi.
        c = conditioning(batch)
        i = jax.random.randint(keys[0], (count,), 1, steps)
        t = grid_time(i, steps)
        b = 1 - t
        xi_d, xi_g, z = (jax.random.normal(key, actions.shape) for key in keys[1:4])
        y_d = t * actions + b * xi_d

        def behavior(net):
            def loss_fn(params):
                loss = jnp.square(net.select('behavior_score')(obs, y_d, t, params=params) - xi_d).mean()
                return loss, {'behavior/score_loss': loss}
            net, result = descend(net, 'behavior', self.GROUPS['behavior'], loss_fn)
            return net, {**dict.fromkeys(STUDENT_METRICS, jnp.zeros(())), **result,
                         'accounting/actor_updates': jnp.zeros(())}

        def student_and_actor(net):
            # n_q starts from the frozen n_mu; its Adam state has never stepped.
            first = net.step == cfg['behavior_pretrain_steps'] + 1
            params = net.params
            student = jax.tree_util.tree_map(lambda m, q: jnp.where(first, m, q),
                                             params['modules_behavior_score'], params['modules_student_score'])
            net = net.replace(params={**params, 'modules_student_score': student})
            y_g = sg(t * generator(net, cfg, c, z, jnp.full_like(i, steps)) + b * xi_g)

            def student_loss(params):
                loss = jnp.square(net.select('student_score')(c, y_g, t, params=params) - xi_g).mean()
                return loss, {'student/score_loss': loss}
            net, result = descend(net, 'student', self.GROUPS['student'], student_loss)
            # d_i = S_q - S_mu - grad U_i / alpha at the same detached point, S = -n/(1-t_i), pre-update U.
            grad_u = jax.grad(lambda x: time_critic(snapshot, 'tc_critic', cfg, c, x, i).mean(0).sum())(y_g)
            behavior_noise = net.select('behavior_score')(c, y_g, t)
            student_noise = net.select('student_score')(c, y_g, t)
            direction = proxy_direction(behavior_noise, student_noise, grad_u, t, cfg['alpha'])

            def actor_loss(params):
                live = t * generator(net, cfg, c, z, jnp.full_like(i, steps), params) + b * xi_g
                loss = (live * direction).sum(-1).mean()
                return loss, {'actor/surrogate': loss}
            active = actor_active(net, cfg)
            net, actor_info = descend(net, 'actor', self.GROUPS['actor'], actor_loss, active)
            gap, value = (behavior_noise - student_noise) / b, grad_u / cfg['alpha']
            result.update(actor_info, **{'accounting/actor_updates': active.astype(jnp.float32),
                                         'actor/value_grad_norm': jnp.linalg.norm(value, axis=-1).mean(),
                                         'actor/score_gap_norm': jnp.linalg.norm(gap, axis=-1).mean(),
                                         'behavior/score_loss': jnp.zeros(())})
            return net, result

        pretraining = net.step <= cfg['behavior_pretrain_steps']
        net, phase_info = jax.lax.cond(pretraining, behavior, student_and_actor, net)
        info.update(phase_info, **endpoint_metrics(net, cfg, obs, z, actions),
                    **{'accounting/behavior_updates': pretraining.astype(jnp.float32)})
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
        validate(cfg, 'fm_dmd')
        rng, key = jax.random.split(jax.random.PRNGKey(seed))
        dim, count = ex_actions.shape[-1], cfg['num_qs']
        obs, act = ex_observations, ex_actions
        times = jnp.zeros_like(act[..., :1])
        features = qflow_time_features(times, cfg)

        def vector():
            return ActorVectorField(cfg['actor_hidden_dims'], dim, cfg['actor_layer_norm'])
        modules = dict(critic=Value(cfg['value_hidden_dims'], cfg['layer_norm'], count),
                       target_critic=Value(cfg['value_hidden_dims'], cfg['layer_norm'], count),
                       tc_critic=TimeConditionedCritic(cfg['value_hidden_dims'], cfg['layer_norm'], count),
                       target_tc_critic=TimeConditionedCritic(cfg['value_hidden_dims'], cfg['layer_norm'], count),
                       actor_bc_flow=vector(), actor=vector(), behavior_score=vector(), student_score=vector())
        args = dict(critic=(obs, act), target_critic=(obs, act), tc_critic=(obs, act, features),
                    target_tc_critic=(obs, act, features), actor_bc_flow=(obs, act, times), actor=(obs, act, times),
                    behavior_score=(obs, act, times), student_score=(obs, act, times))
        if cfg['actor_ema']:
            modules['actor_ema'], args['actor_ema'] = modules['actor'], args['actor']
        definition = ModuleDict(modules)
        params = definition.init(key, **args)['params']
        params['modules_target_critic'] = params['modules_critic']
        params['modules_target_tc_critic'] = params['modules_tc_critic']
        if cfg['actor_ema']:
            params['modules_actor_ema'] = params['modules_actor']
        cfg.update(ob_dims=tuple(ex_observations.shape[1:]), action_dim=dim)
        return cls(rng, train_state(definition, params, cls.GROUPS, cfg['lr']), flax.core.freeze(cfg))


def get_config():
    return ml_collections.ConfigDict(dict(COMMON, agent_name='fm_dmd', alpha=3.0, behavior_pretrain_steps=100000))
