"""02. Local DMD with full Q-Flow targets (local_dmd).

The teacher is the repository's two-critic Q-Flow kernel, unchanged (``qflow_teacher_step``): Q on
R + Gamma Q_bar(s', L_0(z_b)), the time-conditioned U on the target Q at the end of the remaining
rollout, and the velocity on a - eps + grad U / lambda. The student never enters a critic target.
The time-conditioned student G_i matches successive solver marginals: with one seed z,
A=T_J(G_J(c,z)) advances the student by one actual teacher step and B=G_{J+1}(c,z) predicts it
directly. Two noise predictors on sigma-blurred A and B give the reverse-KL direction
S_-(y_-) - S_+(y_-) at the blurred student point.
"""
from typing import Any, ClassVar

import flax
import jax
import jax.numpy as jnp
import ml_collections

from ..dmd import train_state
from ..flax_utils import ModuleDict, nonpytree_field
from ..qflow.networks import ActorVectorField, TimeConditionedCritic, Value
from ..qflow_dmd import (COMMON, LOCAL, actor_ema_step, blurred, clean_critic, conditioning, deployment,
                         endpoint_metrics, local_pair, local_student_step, qflow_teacher_step, qflow_time_features,
                         validate)


class LocalDMDAgent(flax.struct.PyTreeNode):
    rng: Any
    network: Any
    config: Any = nonpytree_field()
    NAME: ClassVar[str] = 'local_dmd'
    GROUPS: ClassVar[dict] = dict(teacher=('modules_critic', 'modules_tc_critic', 'modules_actor_bc_flow'),
                                  score=('modules_score_teacher', 'modules_score_student'), actor=('modules_actor',))

    def action_value(self, observations, actions):
        return clean_critic(self.network, 'critic', self.config, observations, actions).mean(0)

    def clean_label(self, batch, pair, key):
        """None keeps Q-Flow's own target R + Gamma Q_bar(s', L_0(z_b)), independent of the student."""
        return None, {}

    @jax.jit
    def update(self, batch):
        cfg = self.config
        new_rng, rng = jax.random.split(self.rng)
        rng, actor_rng, critic_rng = jax.random.split(rng, 3)  # Q-Flow's own split for its losses
        pair_key, blur_key, label_key, probe_key = jax.random.split(rng, 4)
        obs, actions = batch['observations'], batch['actions']
        net = self.network
        # The local pair and every label come from the pre-update teacher, student and targets.
        c = conditioning(batch)
        pair = blurred(local_pair(net, cfg, c, pair_key), blur_key, cfg['blur_sigma'])
        target, info = self.clean_label(batch, pair, label_key)
        net, teacher_info = qflow_teacher_step(net, self.GROUPS, cfg, batch, critic_rng, actor_rng, target)
        net, student_info = local_student_step(net, self.GROUPS, cfg, c, pair)
        info.update(teacher_info, **student_info,
                    **endpoint_metrics(net, cfg, obs, jax.random.normal(probe_key, actions.shape), actions),
                    **{'accounting/behavior_updates': jnp.zeros(())})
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
        validate(cfg, cls.NAME)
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
                       actor_bc_flow=vector(), actor=vector(), score_teacher=vector(), score_student=vector())
        args = dict(critic=(obs, act), target_critic=(obs, act), tc_critic=(obs, act, features),
                    target_tc_critic=(obs, act, features), actor_bc_flow=(obs, act, times), actor=(obs, act, times),
                    score_teacher=(obs, act, times), score_student=(obs, act, times))
        if cfg['actor_ema']:
            modules['actor_ema'], args['actor_ema'] = modules['actor'], args['actor']
        definition = ModuleDict(modules)
        params = definition.init(key, **args)['params']
        params['modules_target_critic'] = params['modules_critic']
        params['modules_target_tc_critic'] = params['modules_tc_critic']
        if cfg['score_copy_init']:     # n_- starts as n_+, as DMD2's fake score starts from the real one
            params['modules_score_student'] = params['modules_score_teacher']
        if cfg['actor_ema']:
            params['modules_actor_ema'] = params['modules_actor']
        cfg.update(ob_dims=tuple(ex_observations.shape[1:]), action_dim=dim)
        return cls(rng, train_state(definition, params, cls.GROUPS, cfg['lr']), flax.core.freeze(cfg))


def get_config():
    return ml_collections.ConfigDict(dict(COMMON, agent_name='local_dmd', **LOCAL))
