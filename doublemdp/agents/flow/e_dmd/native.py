"""B. Direct intermediate energy and a density-ratio classifier (E_DMD).

Four networks: soft V, intermediate energy U(s,x,t), the behavior-versus-
student logit D(s,x,t), and the one-step actor G(s,z). At the optimum
U_t + tau*D_t = T V + tau*log(p_t/q_t), whose input gradient is the DMD
direction. ``stochastic_dual`` adds the positive head w(s,a,x,t) that replaces
every exponential TD term by its conditional dual.
"""
from typing import Any, ClassVar

import flax
import jax
import jax.numpy as jnp
import ml_collections

from ..dmd import (actor_active, actor_ema_step, aggregate, deployment, descend, dual_ascent, heads, noised, policy,
                   policy_metrics, polyak, sample_times, soft_loss, time_input, time_weight, train_state, validate,
                   with_actor_ema)
from ..flax_utils import ModuleDict, nonpytree_field
from ..fql.networks import ActorVectorField, Value

sg = jax.lax.stop_gradient


class EDMDAgent(flax.struct.PyTreeNode):
    rng: Any
    network: Any
    config: Any = nonpytree_field()
    GROUPS: ClassVar[dict] = dict(value=('modules_value', 'modules_energy'), classifier=('modules_classifier',),
                                  actor=('modules_actor',), dual=('modules_dual',))

    def energy(self, observations, x, t, params=None):
        return aggregate(heads(self.network.select('energy')(observations, time_input(x, t), params=params),
                               self.config['num_qs']), self.config)

    def action_value(self, observations, actions):
        # U_0(s,a) = tau*log E[e^{Y/tau} | s,a] = Q(s,a) for deterministic targets.
        return self.energy(observations, actions, jnp.zeros(actions.shape[:-1] + (1,)))

    def log_weights(self, observations, actions, x, t, params=None):
        """Dual heads: one per energy head at (s,a,x,t), then V's head at t=1."""
        values = self.network.select('dual')(observations, jnp.concatenate([actions, time_input(x, t)], -1), params=params)
        return heads(values, self.config['num_qs'] + 1)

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
        x_g = sg(noised(policy(net, cfg, obs, z), eps_g, t))
        y = sg(batch['rewards'] + cfg['discount'] * batch['masks'] * net.select('target_value')(batch['next_observations']))
        info = {}

        def energy_terms(params, log_w=(None, None)):
            v = net.select('value')(obs, params=params)
            u = heads(net.select('energy')(obs, time_input(x_d, t), params=params), count)
            return soft_loss(v, y, tau, clip, log_w[1]).mean(), soft_loss(u, y, tau, clip, log_w[0]).mean(), v, u

        log_w = (None, None)
        if cfg['stochastic_dual']:
            def dual_weights(params):
                current = self.log_weights(obs, actions, x_d, t, params)[:count]
                state = self.log_weights(obs, actions, eps_d, jnp.ones_like(t), params)[count]
                return current, state

            def dual_objective(params):
                value, energy, _, _ = energy_terms(params, dual_weights(params))
                return value + energy, {}
            net, _ = dual_ascent(net, dual_objective)
            log_w = sg(dual_weights(net.params))
            self = self.replace(network=net)

        # 2. Energy and value on offline examples.
        def value_loss(params):
            value, energy, v, u = energy_terms(params, log_w)
            return value + energy, {'value/value_loss': value, 'value/energy_loss': energy,
                                    'value/v_mean': v.mean(), 'value/u_mean': u.mean()}
        net, value_info = descend(net, 'value', self.GROUPS['value'], value_loss)
        info.update(value_info)

        # 3. Real label 1, detached student label 0, from the same states.
        def classifier_loss(params):
            real = net.select('classifier')(obs, time_input(x_d, t), params=params)
            fake = net.select('classifier')(obs, time_input(x_g, t), params=params)
            loss = jax.nn.softplus(-real).mean() + jax.nn.softplus(fake).mean()
            return loss, {'classifier/loss': loss, 'classifier/real_logit': real.mean(),
                          'classifier/student_logit': fake.mean()}
        net, classifier_info = descend(net, 'classifier', self.GROUPS['classifier'], classifier_loss)
        info.update(classifier_info)

        # 4. Frozen energy and classifier; both input gradients reach G.
        current = self.replace(network=net)

        def actor_loss(params):
            a = policy(net, cfg, obs, z, params)
            x = noised(a, eps_g, t)
            energy = current.energy(obs, x, t)
            ratio = net.select('classifier')(obs, time_input(x, t))
            loss = -((energy + tau * ratio) * time_weight(t, cfg)).mean()
            return loss, {'actor/actor_loss': loss, 'actor/energy': energy.mean(), 'actor/logit': ratio.mean(),
                          **policy_metrics(a, actions)}
        active = actor_active(net, cfg)
        net, actor_info = descend(net, 'actor', self.GROUPS['actor'], actor_loss, active)
        info.update(actor_info, **{'accounting/actor_updates': active.astype(jnp.float32)})
        chosen = jnp.clip(policy(net, cfg, obs, z), -1, 1)
        info['actor/q'] = self.replace(network=net).action_value(obs, chosen).mean()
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
        validate(cfg, 'e_dmd')
        if type(cfg['stochastic_dual']) is not bool:
            raise ValueError('e_dmd stochastic_dual must be true or false')
        rng, key = jax.random.split(jax.random.PRNGKey(seed))
        dim, count = ex_actions.shape[-1], cfg['num_qs']
        times = jnp.zeros_like(ex_actions[..., :1])

        def scalar(heads):
            return Value(cfg['value_hidden_dims'], cfg['layer_norm'], heads)
        modules = dict(value=scalar(1), target_value=scalar(1), energy=scalar(count), classifier=scalar(1),
                       actor=ActorVectorField(cfg['actor_hidden_dims'], dim, cfg['actor_layer_norm']))
        obs, act, noisy = ex_observations, ex_actions, time_input(ex_actions, times)
        args = dict(value=(obs,), target_value=(obs,), energy=(obs, noisy), classifier=(obs, noisy), actor=(obs, act))
        if cfg['stochastic_dual']:
            modules['dual'] = scalar(count + 1)
            args['dual'] = (obs, jnp.concatenate([act, noisy], -1))
        if cfg['actor_ema']:
            modules, args = with_actor_ema(modules, args)
        definition = ModuleDict(modules)
        params = definition.init(key, **args)['params']
        params['modules_target_value'] = params['modules_value']
        if cfg['actor_ema']:
            params['modules_actor_ema'] = params['modules_actor']
        groups = {name: keys for name, keys in cls.GROUPS.items() if all(k in params for k in keys)}
        cfg.update(ob_dims=tuple(ex_observations.shape[1:]), action_dim=dim)
        return cls(rng, train_state(definition, params, groups, cfg['lr']), flax.core.freeze(cfg))


def get_config():
    return ml_collections.ConfigDict(dict(
        agent_name='e_dmd', lr=3e-4, batch_size=256, actor_hidden_dims=(512,) * 4,
        value_hidden_dims=(512,) * 4, layer_norm=True, actor_layer_norm=False, discount=0.99,
        tau=0.005, num_qs=2, q_agg='mean', temperature=1.0, exp_clip=5.0, t_min=0.02, t_max=0.98,
        actor_squash='tanh', actor_warmup_steps=0, actor_interval=5, actor_time_power=0.0,
        actor_ema=0.999, stochastic_dual=False, encoder=None))
