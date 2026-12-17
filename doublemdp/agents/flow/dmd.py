"""Shared pieces of the offline distribution-matching (DMD) agents.

Data sit at t=0 and Gaussian noise at t=1: x=(1-t)a+t*eps. The deployed
policy is a one-step actor a=G(s,z). Every kernel keeps one Adam state per
network group, so the sub-updates of one outer step run in the documented
order inside a single jitted call.
"""
import math

import jax
import jax.numpy as jnp
import optax

from .flax_utils import TrainState


def exp_linear(z, clip):
    """e^z, continued linearly (and C^1) above ``clip`` to bound gradients."""
    top = jnp.minimum(z, clip)
    return jnp.exp(top) * (1 + z - top)


def exp_term(y, h, temperature, clip, log_w=None):
    """tau*(e^{(y-h)/tau}-1), or its conditional dual when ``log_w`` is given.

    The dual tau*e^{(Q-H)/tau} = max_w E[w(Y-H-tau*log w+tau) | s,a,...] needs
    w to be maximized separately; see ``dual_ascent``. Both exponentials use
    the same linear continuation above ``clip``.
    """
    if log_w is None:
        return temperature * (exp_linear((y - h) / temperature, clip) - 1)
    return exp_linear(log_w, clip) * (y - h - temperature * log_w + temperature) - temperature


def soft_loss(h, y, temperature, clip, log_w=None):
    """l(h,y)=h+tau(e^{(y-h)/tau}-1), minimized by h*=tau*log E[e^{y/tau}]."""
    return h + exp_term(y, h, temperature, clip, log_w)


def ratio_fit(f_g, f_d, y, baseline, temperature, clip):
    """Direct_DMD's fitting loss for F; its minimizer is that of l_F for every q_t/mu_t.

    Clipping l_F's exponent (Y-F_D)/tau caps the data term's slope at e^clip, so where
    q_t/mu_t > e^clip, F_G -> -inf lowers l_F without bound. Here the clip acts on the
    F-independent advantage (Y-b)/tau with b=V(s). The two terms' slopes keep the ratio
    e^{(Y'-F)/tau}, Y'=min(Y, b+tau*clip), so the unique minimizer is
    F=tau*log(mu_t E[e^{Y'/tau}|x]/q_t), and every per-example slope stays below e^clip.
    """
    advantage = jnp.minimum((y - baseline) / temperature, clip)
    student = temperature * jax.nn.elu((f_g - baseline) / temperature)
    return student + temperature * jnp.exp(advantage) * exp_linear((baseline - f_d) / temperature, 0.)


def heads(values, count):
    """Value modules drop the ensemble axis for one head; restore it."""
    return values if count > 1 else values[None]


def aggregate(values, config):
    """Combine ensemble heads as FQL's q_agg: their mean, or their minimum for pessimism off the data."""
    return values.min(0) if config['q_agg'] == 'min' else values.mean(0)


def sample_times(key, count, config):
    low, high = config['t_min'], config['t_max']
    return low + (high - low) * jax.random.uniform(key, (count, 1))


def noised(actions, noise, t):
    return (1 - t) * actions + t * noise


def time_input(x, t):
    return jnp.concatenate([x, jnp.broadcast_to(t, x.shape[:-1] + (1,))], -1)


def train_state(definition, params, groups, lr):
    """One Adam state per named group of ModuleDict entries."""
    tx = optax.adam(lr)
    state = {name: tx.init({k: params[k] for k in keys}) for name, keys in groups.items()}
    return TrainState(step=1, apply_fn=definition.apply, model_def=definition,
                      params=params, tx=tx, opt_state=state)


def descend(network, group, keys, loss_fn, active=True):
    """One Adam step of ``keys``; every other parameter is a fixed input.

    A traced ``active=False`` keeps the parameters and Adam state unchanged.
    """
    own = {k: network.params[k] for k in keys}
    grads, info = jax.grad(lambda p: loss_fn({**network.params, **p}), has_aux=True)(own)
    updates, state = network.tx.update(grads, network.opt_state[group], own)
    updated = {**network.params, **optax.apply_updates(own, updates)}
    step = network.replace(params=updated, opt_state={**network.opt_state, group: state})
    if active is True:
        return step, info
    return jax.tree_util.tree_map(lambda new, old: jnp.where(active, new, old), step, network), info


def time_weight(t, config):
    """Per-example actor weight t**actor_time_power. Any positive weight keeps each KL_t optimum."""
    return t[..., 0] ** config['actor_time_power']


def actor_active(network, config):
    """After ``actor_warmup_steps`` updates, the actor steps once every ``actor_interval`` updates."""
    return (network.step > config['actor_warmup_steps']) & (network.step % config['actor_interval'] == 0)


def dual_ascent(network, objective):
    """One ascent step of the positive head w on the conditional dual."""
    def negated(params):
        value, info = objective(params)
        return -value, info
    return descend(network, 'dual', ('modules_dual',), negated)


def polyak(params, online, target, rate):
    params = dict(params)
    params[target] = jax.tree_util.tree_map(lambda p, q: rate * p + (1 - rate) * q, params[online], params[target])
    return params


SQUASHES = ('tanh', 'none')


def policy(network, config, observations, noise, params=None):
    """G(s,z). ``actor_squash='tanh'`` keeps every student action in the box."""
    raw = network.select('actor')(observations, noise, params=params)
    return jnp.tanh(raw) if config['actor_squash'] == 'tanh' else raw


def policy_metrics(actions, data):
    return {'actor/mse': jnp.square(jnp.clip(actions, -1, 1) - data).mean(),
            'actor/saturation': (jnp.abs(actions) > .99).mean()}


def with_actor_ema(modules, args):
    """Declare the deployed EMA actor beside the trained one; its parameters start equal."""
    modules['actor_ema'], args['actor_ema'] = modules['actor'], args['actor']
    return modules, args


def actor_ema_step(params, config):
    """Polyak-average the actor for deployment; ``actor_ema=0`` deploys the trained actor."""
    if not config['actor_ema']:
        return params
    return polyak(params, 'modules_actor', 'modules_actor_ema', 1 - config['actor_ema'])


def deployment(agent, observations, key):
    """One actor call from Gaussian noise; the bounded action is deployed."""
    noise = jax.random.normal(key, observations.shape[:-1] + (agent.config['action_dim'],))
    params = agent.network.params
    if agent.config['actor_ema']:
        params = {**params, 'modules_actor': params['modules_actor_ema']}
    raw = policy(agent.network, agent.config, observations, noise, params)
    return dict(noise=noise, raw_actions=raw, actions=jnp.clip(raw, -1, 1))


def validate(config, name):
    """Checks shared by all three kernels; raise before any parameter exists."""
    if config.get('target_learning', {}).get('mode', 'native') != 'native':
        raise ValueError(f'{name} defines its own value objectives; target_learning.mode must be native')
    if config.get('encoder') is not None:
        raise ValueError(f'{name} has no native encoder; image inputs use the explicit per-network CNN port')
    for key in ('temperature', 'exp_clip', 'lr'):
        if not math.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f'{name} {key} must be finite and positive')
    if config['q_agg'] not in ('mean', 'min'):
        raise ValueError(f"{name} q_agg must be 'mean' or 'min'")
    if not 0 < config['t_min'] < config['t_max'] < 1:
        raise ValueError(f'{name} requires 0 < t_min < t_max < 1')
    if not 0 < config['tau'] <= 1:
        raise ValueError(f'{name} target rate tau must lie in (0, 1]')
    if config['actor_squash'] not in SQUASHES:
        raise ValueError(f'{name} actor_squash must be one of {SQUASHES}')
    if type(config['num_qs']) is not int or config['num_qs'] < 1:
        raise ValueError(f'{name} num_qs must be a positive integer')
    for key in ('actor_warmup_steps', 'behavior_pretrain_steps'):
        if key in config and (type(config[key]) is not int or config[key] < 0):
            raise ValueError(f'{name} {key} must be a nonnegative integer')
    if not 0 <= config['actor_ema'] < 1:
        raise ValueError(f'{name} actor_ema must lie in [0, 1)')
    if not math.isfinite(config['actor_time_power']) or config['actor_time_power'] < 0:
        raise ValueError(f'{name} actor_time_power must be finite and nonnegative')
    if 'actor_interval' in config and (type(config['actor_interval']) is not int or config['actor_interval'] < 1):
        raise ValueError(f'{name} actor_interval must be a positive integer')


def one_step_cost(adapter):
    """Deployment cost: one actor call, no candidates and no critic ranking."""
    return dict(candidate_count=1, actor_calls=1, nfe=1, critic_evaluations=0,
                critic_ensemble_size=adapter.config['num_qs'], action_chunk_length=adapter.action_chunk_length)
