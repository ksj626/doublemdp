"""C. Direct Bellman distribution matching (Direct_DMD).

Three networks: soft V, one scalar F(s,x,t) fitted to the unnormalized
teacher-to-student ratio in reward units, and the one-step actor G(s,z). At the
optimum F_t = T V + tau*log(p_t/q_t); F is fitted with ``ratio_fit``, which keeps that
minimizer where the clipped l_F has none. ``value_backup`` selects C1
(``pure_noise``) or C2 (``intermediate``, fitted on a fresh batch).
``stochastic_dual`` adds the positive head w(s,a,x,t) for stochastic targets.
"""
from typing import Any, ClassVar

import flax
import jax
import jax.numpy as jnp
import ml_collections

from ..dmd import (actor_active, actor_ema_step, aggregate, deployment, descend, dual_ascent, exp_term, heads, noised, policy,
                   policy_metrics, polyak, ratio_fit, sample_times, soft_loss, time_input, time_weight, train_state, validate,
                   with_actor_ema)
from ..flax_utils import ModuleDict, nonpytree_field
from ..fql.networks import ActorVectorField, Value

sg = jax.lax.stop_gradient
BACKUPS = ('pure_noise', 'intermediate')


class DirectDMDAgent(flax.struct.PyTreeNode):
    rng: Any
    network: Any
    config: Any = nonpytree_field()
    GROUPS: ClassVar[dict] = dict(ratio=('modules_ratio',), value=('modules_value',),
                                  actor=('modules_actor',), dual=('modules_dual',))

    def ratio(self, observations, x, t, params=None):
        return heads(self.network.select('ratio')(observations, time_input(x, t), params=params), self.config['num_qs'])

    def log_weights(self, observations, actions, x, t, params=None):
        """Dual heads: one per ratio head at (s,a,x,t), then V's head at t=1."""
        values = self.network.select('dual')(observations, jnp.concatenate([actions, time_input(x, t)], -1), params=params)
        return heads(values, self.config['num_qs'] + 1)

    def samples(self, batch, key):
        """Targets, times and paired real/student latents for one batch."""
        cfg = self.config
        t_key, d_key, g_key, z_key = jax.random.split(key, 4)
        obs, actions = batch['observations'], batch['actions']
        t = sample_times(t_key, len(actions), cfg)
        eps_d, eps_g, z = (jax.random.normal(k, actions.shape) for k in (d_key, g_key, z_key))
        target = self.network.select('target_value')(batch['next_observations'])
        y = sg(batch['rewards'] + cfg['discount'] * batch['masks'] * target)
        x_g = sg(noised(policy(self.network, cfg, obs, z), eps_g, t))
        return dict(obs=obs, actions=actions, t=t, eps_d=eps_d, eps_g=eps_g, z=z, y=y,
                    x_d=noised(actions, eps_d, t), x_g=x_g, baseline=sg(self.network.select('value')(obs)))

    def dual_weights(self, s, params=None):
        count = self.config['num_qs']
        current = self.log_weights(s['obs'], s['actions'], s['x_d'], s['t'], params)[:count]
        state = self.log_weights(s['obs'], s['actions'], s['eps_d'], jnp.ones_like(s['t']), params)[count]
        return current, state

    def ratio_loss(self, s, params=None, log_w=None):
        """Per-example l_F = F_G + tau*(e^{(Y-F_D)/tau}-1) and the loss that fits F, averaged over heads.

        The stochastic dual keeps l_F: its w grows with Y-F_D, so a minimizer exists.
        """
        tau, clip = self.config['temperature'], self.config['exp_clip']
        f_d, f_g = self.ratio(s['obs'], s['x_d'], s['t'], params), self.ratio(s['obs'], s['x_g'], s['t'], params)
        value = (f_g + exp_term(s['y'], f_d, tau, clip, log_w)).mean(0)
        fit = value if log_w is not None else ratio_fit(f_g, f_d, s['y'], s['baseline'], tau, clip).mean(0)
        return value, fit, f_d, f_g

    @jax.jit
    def update(self, batch, fresh=None):
        cfg = self.config
        tau, clip, intermediate = cfg['temperature'], cfg['exp_clip'], cfg['value_backup'] == 'intermediate'
        rng, key, fresh_key = jax.random.split(self.rng, 3)
        s = self.samples(batch, key)
        net = self.network
        log_w = (None, None)
        if cfg['stochastic_dual']:
            def dual_objective(params):
                weights = self.dual_weights(s, params)
                total = self.ratio_loss(s, log_w=weights[0])[0].mean()
                if not intermediate:
                    total += soft_loss(net.select('value')(s['obs']), s['y'], tau, clip, weights[1]).mean()
                return total, {}
            net, _ = dual_ascent(net, dual_objective)
            self = self.replace(network=net)
            log_w = sg(self.dual_weights(s))

        # 2. Ratio scalar with the student held fixed.
        def ratio_objective(params):
            value, fit, f_d, f_g = self.ratio_loss(s, params, log_w[0])
            return fit.mean(), {'ratio/ratio_loss': value.mean(), 'ratio/f_data': f_d.mean(), 'ratio/f_student': f_g.mean(),
                                'ratio/student_below_v': (f_g < s['baseline']).mean()}
        net, info = descend(net, 'ratio', self.GROUPS['ratio'], ratio_objective)
        current = self.replace(network=net)

        # 3. State value: C1 soft backup, or C2 regression onto l_F on a fresh batch.
        if intermediate:
            f = current.samples(batch if fresh is None else fresh, fresh_key)
            weights = current.dual_weights(f)[0] if cfg['stochastic_dual'] else None
            target = sg(current.ratio_loss(f, log_w=weights)[0])

            def value_loss(params):
                v = net.select('value')(f['obs'], params=params)
                loss = jnp.square(v - target).mean()
                return loss, {'value/value_loss': loss, 'value/v_mean': v.mean(), 'value/backup': target.mean()}
        else:
            def value_loss(params):
                v = net.select('value')(s['obs'], params=params)
                loss = soft_loss(v, s['y'], tau, clip, log_w[1]).mean()
                return loss, {'value/value_loss': loss, 'value/v_mean': v.mean()}
        net, value_info = descend(net, 'value', self.GROUPS['value'], value_loss)
        info.update(value_info)

        # 4. Frozen ratio; its input gradient trains the actor.
        def actor_loss(params):
            a = policy(net, cfg, s['obs'], s['z'], params)
            f = aggregate(current.ratio(s['obs'], noised(a, s['eps_g'], s['t']), s['t']), cfg)
            loss = -(f * time_weight(s['t'], cfg)).mean()
            return loss, {'actor/actor_loss': loss, **policy_metrics(a, s['actions'])}
        active = actor_active(net, cfg)
        net, actor_info = descend(net, 'actor', self.GROUPS['actor'], actor_loss, active)
        info.update(actor_info, **{'accounting/actor_updates': active.astype(jnp.float32)})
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
        validate(cfg, 'direct_dmd')
        if cfg['value_backup'] not in BACKUPS:
            raise ValueError(f'direct_dmd value_backup must be one of {BACKUPS}')
        if type(cfg['stochastic_dual']) is not bool:
            raise ValueError('direct_dmd stochastic_dual must be true or false')
        rng, key = jax.random.split(jax.random.PRNGKey(seed))
        dim, count = ex_actions.shape[-1], cfg['num_qs']
        times = jnp.zeros_like(ex_actions[..., :1])

        def scalar(heads):
            return Value(cfg['value_hidden_dims'], cfg['layer_norm'], heads)
        modules = dict(value=scalar(1), target_value=scalar(1), ratio=scalar(count),
                       actor=ActorVectorField(cfg['actor_hidden_dims'], dim, cfg['actor_layer_norm']))
        obs, act, noisy = ex_observations, ex_actions, time_input(ex_actions, times)
        args = dict(value=(obs,), target_value=(obs,), ratio=(obs, noisy), actor=(obs, act))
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
        agent_name='direct_dmd', lr=3e-4, batch_size=256, actor_hidden_dims=(512,) * 4,
        value_hidden_dims=(512,) * 4, layer_norm=True, actor_layer_norm=False, discount=0.99,
        tau=0.005, num_qs=2, q_agg='mean', temperature=1.0, exp_clip=5.0, t_min=0.02, t_max=0.98,
        actor_squash='none', actor_warmup_steps=0, actor_interval=5, actor_time_power=0.0,
        actor_ema=0.999, value_backup='pure_noise', stochastic_dual=False, encoder=None))
