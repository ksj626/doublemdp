"""04. Direct Bellman learning with local Q-Flow DMD (direct_qflow_dmd).

One time-conditioned value U(s,x,t_i) serves every time, with Q(s,a) = U_K(s,a); there is no
separate clean critic and no suffix rollout. Both TD labels use two local teacher steps:
    P5  Y_K = R + Gamma (U_bar_K(s', G_K(s', z_b)) + K [U_bar_{J+1}(s', A) - U_bar_{J+1}(s', B)]),
    A2  Y_k = Y_K + (K-k) [U_bar_{I+1}(s, T_I(X_I)) - U_bar_{I+1}(s, X_{I+1})],  I ~ U{k..K-1},
where X_k, X_I, X_{I+1} share one logged action and bridge seed, and A2 sits outside Gamma.
U regresses U_K(s,a) on Y_K and U_k(s,X_k) on Y_k as one 2N batch. Velocity and local DMD are
as in local_dmd.
"""
from typing import Any, ClassVar

import flax
import jax
import jax.numpy as jnp
import ml_collections

from ..dmd import descend, train_state
from ..flax_utils import ModuleDict, nonpytree_field
from ..qflow.networks import ActorVectorField, TimeConditionedCritic
from ..qflow_dmd import (COMMON, LOCAL, actor_ema_step, aggregate, blurred, bridge, conditioning, deployment,
                         endpoint_metrics, generator, local_pair, local_student_step, paired_correction, polyak,
                         qflow_time_features, sg, teacher_step, time_critic, validate, velocity_loss, velocity_target)


class DirectQFlowDMDAgent(flax.struct.PyTreeNode):
    rng: Any
    network: Any
    config: Any = nonpytree_field()
    GROUPS: ClassVar[dict] = dict(value=('modules_value',), velocity=('modules_actor_bc_flow',),
                                  score=('modules_score_teacher', 'modules_score_student'), actor=('modules_actor',))

    def value(self, name, observations, x, index):
        return aggregate(time_critic(self.network, name, self.config, observations, x, index), self.config)

    def action_value(self, observations, actions):
        """Q(s,a) = U_K(s,a), the replica mean."""
        index = jnp.full(actions.shape[:-1], self.config['flow_steps'], jnp.int32)
        return time_critic(self.network, 'value', self.config, observations, actions, index).mean(0)

    @jax.jit
    def update(self, batch):
        cfg = self.config
        steps = cfg['flow_steps']
        rng, pair_key, blur_key, end_key, k_key, i_key, eps_key, probe_key = jax.random.split(self.rng, 8)
        obs, actions = batch['observations'], batch['actions']
        count = actions.shape[0]
        net = self.network
        full = jnp.full((count,), steps, jnp.int32)

        # 1. P5 at c=s' (Gamma=0 on terminal rows, where c=s feeds distillation only).
        c = conditioning(batch)
        pair = blurred(local_pair(net, cfg, c, pair_key), blur_key, cfg['blur_sigma'])
        endpoint = generator(net, cfg, c, jax.random.normal(end_key, actions.shape), full)
        plugin = self.value('target_value', c, endpoint, full)
        correction = paired_correction(lambda o, x, i: self.value('target_value', o, x, i), cfg, c, pair)
        y_clean = sg(cfg['reward_scale'] * batch['rewards'] + cfg['discount'] * batch['masks'] * (plugin + correction))

        # 2. A2 on the logged bridge at s, outside the discount.
        k = jax.random.randint(k_key, (count,), 0, steps)
        inner = k + jnp.floor(jax.random.uniform(i_key, (count,)) * (steps - k)).astype(k.dtype)
        inner = jnp.minimum(inner, steps - 1)
        eps = jax.random.normal(eps_key, actions.shape)
        x_k, v_target = velocity_target(net, 'value', cfg, obs, actions, eps, k)
        advanced = teacher_step(net, cfg, obs, bridge(actions, eps, inner, steps), inner)
        logged = bridge(actions, eps, inner + 1, steps)
        bridge_correction = (steps - k) * (self.value('target_value', obs, advanced, inner + 1)
                                           - self.value('target_value', obs, logged, inner + 1))
        y_inner = sg(y_clean + bridge_correction)

        # 3. One 2N regression: half at time K on the logged action, half at k < K on X_k.
        inputs = jnp.concatenate([actions, x_k]), jnp.concatenate([full, k])
        targets = jnp.concatenate([y_clean, y_inner])
        states = jnp.concatenate([obs, obs])

        def value_loss(params):
            u = time_critic(net, 'value', cfg, states, inputs[0], inputs[1], params)
            loss = jnp.square(u - targets).mean()
            return loss, {'critic/value_loss': loss, 'critic/q_mean': u[:, :count].mean(),
                          'critic/u_mean': u[:, count:].mean()}
        net, info = descend(net, 'value', self.GROUPS['value'], value_loss)
        net, teacher_info = descend(net, 'velocity', self.GROUPS['velocity'],
                                    lambda p: velocity_loss(net, obs, x_k, k, v_target, cfg, p))
        net = net.replace(params=polyak(net.params, 'modules_value', 'modules_target_value', cfg['tau']))

        # 4. Local distillation on the same pair.
        net, student_info = local_student_step(net, self.GROUPS, cfg, c, pair)
        info.update(teacher_info, **student_info,
                    **endpoint_metrics(net, cfg, obs, jax.random.normal(probe_key, actions.shape), actions),
                    **{'bootstrap/plugin': plugin.mean(), 'bootstrap/correction': correction.mean(),
                       'bootstrap/correction_std': correction.std(),
                       'bootstrap/bridge_correction': bridge_correction.mean(),
                       'bootstrap/bridge_correction_std': bridge_correction.std(),
                       'accounting/behavior_updates': jnp.zeros(())})
        net = net.replace(step=net.step + 1, params=actor_ema_step(net.params, cfg))
        return self.replace(network=net, rng=rng), info

    def deployment_trace(self, observations, key):
        return deployment(self, observations, key)

    @jax.jit
    def sample_actions(self, observations, seed=None, temperature=1.0):
        return deployment(self, observations, seed)['actions']

    @classmethod
    def create(cls, seed, ex_observations, ex_actions, config):
        cfg = dict(config)
        validate(cfg, 'direct_qflow_dmd')
        rng, key = jax.random.split(jax.random.PRNGKey(seed))
        dim, count = ex_actions.shape[-1], cfg['num_qs']
        obs, act = ex_observations, ex_actions
        times = jnp.zeros_like(act[..., :1])
        features = qflow_time_features(times, cfg)

        def vector():
            return ActorVectorField(cfg['actor_hidden_dims'], dim, cfg['actor_layer_norm'])
        modules = dict(value=TimeConditionedCritic(cfg['value_hidden_dims'], cfg['layer_norm'], count),
                       target_value=TimeConditionedCritic(cfg['value_hidden_dims'], cfg['layer_norm'], count),
                       actor_bc_flow=vector(), actor=vector(), score_teacher=vector(), score_student=vector())
        args = dict(value=(obs, act, features), target_value=(obs, act, features), actor_bc_flow=(obs, act, times),
                    actor=(obs, act, times), score_teacher=(obs, act, times), score_student=(obs, act, times))
        if cfg['actor_ema']:
            modules['actor_ema'], args['actor_ema'] = modules['actor'], args['actor']
        definition = ModuleDict(modules)
        params = definition.init(key, **args)['params']
        params['modules_target_value'] = params['modules_value']
        if cfg['score_copy_init']:     # n_- starts as n_+, as DMD2's fake score starts from the real one
            params['modules_score_student'] = params['modules_score_teacher']
        if cfg['actor_ema']:
            params['modules_actor_ema'] = params['modules_actor']
        cfg.update(ob_dims=tuple(ex_observations.shape[1:]), action_dim=dim)
        return cls(rng, train_state(definition, params, cls.GROUPS, cfg['lr']), flax.core.freeze(cfg))


def get_config():
    return ml_collections.ConfigDict(dict(COMMON, agent_name='direct_qflow_dmd', **LOCAL))
