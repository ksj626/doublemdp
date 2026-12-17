"""Shared pieces of the Q-Flow DMD agents: fm_dmd, local_dmd, paired_dmd and direct_qflow_dmd.

Time runs from Gaussian noise (t=0) to the action (t=1) on the grid t_i=i/K, K=flow_steps, as in
the repository's Q-Flow, whose kernel is the multi-step teacher of stages 01-03.
One frozen velocity snapshot gives the teacher step T_i(x)=P_{i+1}(x+v(s,x,t_i)/K), where P_K
clips to the action box and P_i is the identity below K. L_i=T_{K-1}...T_i is the remaining
rollout and X_i=(1-t_i)eps+t_i a the logged bridge. The student is one time-conditioned map
G_i(s,z)=P_i((1-t_i)z+t_i g(s,z,t_i)); deployment is the single call G_K(s,z). Each update runs
its sub-steps in the documented order inside one jitted call, with one Adam state per network
group (``dmd.train_state``).
"""
import math

import jax
import jax.numpy as jnp

from .dmd import descend, heads, polyak
from .qflow.native import fourier_time_embed

sg = jax.lax.stop_gradient


def grid_time(index, steps):
    """Integer grid indices [...] -> times i/K with a trailing feature axis [..., 1]."""
    return (jnp.asarray(index).astype(jnp.float32) / steps)[..., None]


def bridge(actions, noise, index, steps):
    t = grid_time(index, steps)
    return (1 - t) * noise + t * actions


def aggregate(values, config):
    """Mean of the critic replicas for queries, or their minimum with ``q_agg='min'``."""
    return values.min(0) if config['q_agg'] == 'min' else values.mean(0)


def time_critic(network, name, config, observations, x, index, params=None):
    """Replicas [E, N] of a time-conditioned critic at grid index i (Fourier time features)."""
    features = qflow_time_features(grid_time(index, config['flow_steps']), config)
    return heads(network.select(name)(observations, x, features, params=params), config['num_qs'])


def clean_critic(network, name, config, observations, actions, params=None):
    return heads(network.select(name)(observations, actions, params=params), config['num_qs'])


def teacher_step(network, config, observations, x, index):
    """T_i(x) for per-row indices i; rows whose destination is K are clipped to the box."""
    steps = config['flow_steps']
    x = x + network.select('actor_bc_flow')(observations, x, grid_time(index, steps)) / steps
    return jnp.where((index + 1 >= steps)[..., None], jnp.clip(x, -1, 1), x)


def generator(network, config, observations, noise, index, params=None):
    """G_i(s,z)=P_i((1-t_i)z+t_i g(s,z,t_i)); G_0=z exactly and G_K is the deployed action."""
    t = grid_time(index, config['flow_steps'])
    x = (1 - t) * noise + t * network.select('actor')(observations, noise, t, params=params)
    return jnp.where((jnp.asarray(index) >= config['flow_steps'])[..., None], jnp.clip(x, -1, 1), x)


def velocity_target(network, name, config, observations, actions, noise, index):
    """The logged bridge point X_k and sg[a-eps+grad_x U_k(s,X_k)/lambda] with the online U (replica mean)."""
    x = bridge(actions, noise, index, config['flow_steps'])
    grad = jax.grad(lambda x: time_critic(network, name, config, observations, x, index).mean(0).sum())(x)
    return x, sg(actions - noise + grad / config['guidance_lambda'])


def velocity_loss(network, observations, x, index, target, config, params):
    pred = network.select('actor_bc_flow')(observations, x, grid_time(index, config['flow_steps']), params=params)
    loss = jnp.square(pred - target).mean()
    return loss, {'teacher/velocity_loss': loss}


# The two-critic teacher of stages 01-03 is the repository's Q-Flow kernel (qflow/native.py,
# actor_loss_type='grad'), copied line for line with its module names, RNG splits and losses.
# Only paired_dmd replaces the next-state bootstrap of the outer critic.

def qflow_time_features(t, config):
    return fourier_time_embed(t, embed_dim=config['time_embed_dim']) if config['use_time_embed'] else t


def teacher_actions(network, config, observations, seed):
    """Q-Flow's native ``sample_actions``: K Euler steps from Gaussian noise, then the box clip."""
    action_seed, noise_seed = jax.random.split(seed)
    actions = jax.random.normal(action_seed, (*observations.shape[: -len(config['ob_dims'])], config['action_dim']))
    for i in range(config['flow_steps']):
        t = jnp.full((*observations.shape[:-1], 1), i / config['flow_steps'])
        vels = network.select('actor_bc_flow')(observations, actions, t)
        actions = actions + vels / config['flow_steps']
    return jnp.clip(actions, -1, 1)


def qflow_critic_loss(network, config, batch, grad_params, rng, target_q_outer=None):
    """Q-Flow's native critic loss: outer TD on (s,a) plus inner distillation at continuous t."""
    batch_size, action_dim = batch['actions'].shape
    rng, next_rng, x_rng, t_rng = jax.random.split(rng, 4)
    if target_q_outer is None:
        next_actions = teacher_actions(network, config, batch['next_observations'], next_rng)
        next_qs = network.select('target_critic')(batch['next_observations'], next_actions)
        next_q = next_qs.mean(axis=0) if config['q_agg'] == 'mean' else next_qs.min(axis=0)
        target_q_outer = config['reward_scale'] * batch['rewards'] + config['discount'] * batch['masks'] * next_q
    q_outer = network.select('critic')(batch['observations'], batch['actions'], params=grad_params)
    outer_loss = jnp.mean((q_outer - target_q_outer) ** 2)

    x_0 = jax.random.normal(x_rng, (batch_size, action_dim))
    x_1 = batch['actions']
    t_continuous = jax.random.uniform(t_rng, (batch_size, 1), minval=0.0, maxval=1.0)
    x_t = (1.0 - t_continuous) * x_0 + t_continuous * x_1
    t_features = qflow_time_features(t_continuous, config)
    inner_qs = network.select('tc_critic')(batch['observations'], x_t, t_features, params=grad_params)
    if inner_qs.shape[0] > 1:
        inner_q_t = inner_qs.mean(axis=0) if config['q_agg'] == 'mean' else inner_qs.min(axis=0)
    else:
        inner_q_t = inner_qs.squeeze(0)

    max_dt = 1.0 / config['flow_steps']
    x_curr, t_curr = x_t, t_continuous
    for _ in range(config['flow_steps']):
        step_dt = jnp.clip(1.0 - t_curr, 0.0, max_dt)
        vels = network.select('actor_bc_flow')(batch['observations'], x_curr, t_curr, is_encoded=True)
        x_curr = x_curr + vels * step_dt
        t_curr = t_curr + step_dt
    x_1_pred = jnp.clip(x_curr, -1, 1)
    target_q_outers = network.select('target_critic')(batch['observations'], x_1_pred)
    target_value = target_q_outers.mean(axis=0) if config['q_agg'] == 'mean' else target_q_outers.min(axis=0)
    distillation_loss = jnp.mean((inner_q_t - jax.lax.stop_gradient(target_value)) ** 2)
    return outer_loss + distillation_loss, {
        'critic/outer_loss': outer_loss, 'critic/distillation_loss': distillation_loss,
        'critic/q_outer_mean': q_outer.mean(), 'critic/q_inner_mean': inner_q_t.mean()}


def qflow_velocity_loss(network, config, batch, grad_params, rng):
    """Q-Flow's native gradient-matching actor loss for the multi-step teacher velocity."""
    batch_size, action_dim = batch['actions'].shape
    rng, x_rng, t_rng = jax.random.split(rng, 3)
    x_0 = jax.random.normal(x_rng, (batch_size, action_dim))
    x_1 = batch['actions']
    t = jax.random.uniform(t_rng, (batch_size, 1), minval=0.0, maxval=1.0)
    x_t = (1.0 - t) * x_0 + t * x_1
    u_t = x_1 - x_0
    observations = batch['observations']
    pred_vel = network.select('actor_bc_flow')(observations, x_t, t, is_encoded=True, params=grad_params)
    t_features = qflow_time_features(t, config)
    grad_v = jax.grad(lambda a: network.select('tc_critic')(observations, a, t_features).mean(axis=0).sum())(x_t)
    v_target = u_t + 1.0 / (config['guidance_lambda'] + 1e-8) * jax.lax.stop_gradient(grad_v)
    loss = jnp.mean((pred_vel - jax.lax.stop_gradient(v_target)) ** 2)
    return loss, {'teacher/velocity_loss': loss}


def qflow_teacher_step(network, groups, config, batch, critic_rng, actor_rng, target_q_outer=None):
    """One Adam step of Q, U and the velocity on Q-Flow's summed loss; then Q-Flow's target updates,
    which (as in QFlowAgent.target_update) average toward the online weights from before this step."""
    before = network.params

    def loss_fn(params):
        critic, critic_info = qflow_critic_loss(network, config, batch, params, critic_rng, target_q_outer)
        actor, actor_info = qflow_velocity_loss(network, config, batch, params, actor_rng)
        return critic + actor, {**critic_info, **actor_info}
    network, info = descend(network, 'teacher', groups['teacher'], loss_fn)
    params = dict(network.params)
    for name in ('critic', 'tc_critic'):
        params[f'modules_target_{name}'] = polyak(before, f'modules_{name}', f'modules_target_{name}',
                                                  config['tau'])[f'modules_target_{name}']
    return network.replace(params=params), info


def proxy_direction(behavior, student, value_grad, t, alpha):
    """fm_dmd: d_i = S_q - S_mu - grad U_i / alpha with S = -n/(1-t_i), all at one detached point."""
    return sg((behavior - student) / (1 - t) - value_grad / alpha)


def conditioning(batch):
    """c = s' on continuing rows and c = s on terminal rows, for every agent alike."""
    return jnp.where(batch['masks'][:, None] > 0, batch['next_observations'], batch['observations'])


def local_pair(network, config, observations, key):
    """A=T_J(G_J(c,z)) and B=G_{J+1}(c,z) from one seed, both at destination time t_{J+1}."""
    index_key, noise_key = jax.random.split(key)
    count, dim = observations.shape[0], config['action_dim']
    index = jax.random.randint(index_key, (count,), 0, config['flow_steps'])
    noise = jax.random.normal(noise_key, (count, dim))
    start = generator(network, config, observations, noise, index)
    teacher = teacher_step(network, config, observations, start, index)
    student = generator(network, config, observations, noise, index + 1)
    return dict(index=index, noise=noise, teacher=sg(teacher), student=sg(student))


def blurred(pair, key, sigma):
    plus, minus = jax.random.normal(key, (2,) + pair['teacher'].shape)
    return dict(pair, xi_plus=plus, xi_minus=minus,
                y_plus=pair['teacher'] + sigma * plus, y_minus=pair['student'] + sigma * minus)


def score_loss(network, config, observations, pair, params):
    """Noise regression of n_+ on the blurred teacher-advanced samples and n_- on the student's."""
    t = grid_time(pair['index'] + 1, config['flow_steps'])
    plus = network.select('score_teacher')(observations, pair['y_plus'], t, params=params)
    minus = network.select('score_student')(observations, pair['y_minus'], t, params=params)
    loss_plus, loss_minus = jnp.square(plus - pair['xi_plus']).mean(), jnp.square(minus - pair['xi_minus']).mean()
    return loss_plus + loss_minus, {'score/teacher_loss': loss_plus, 'score/student_loss': loss_minus}


def local_direction(network, config, observations, pair):
    """sg[S_-(y_-) - S_+(y_-)] = sg[(n_+(y_-) - n_-(y_-))/sigma], both scores at the noisy student point."""
    t = grid_time(pair['index'] + 1, config['flow_steps'])
    plus = network.select('score_teacher')(observations, pair['y_minus'], t)
    minus = network.select('score_student')(observations, pair['y_minus'], t)
    return sg((plus - minus) / config['blur_sigma'])


def local_actor_loss(network, config, observations, pair, direction, params):
    """DMD surrogate E[B_live . d]; B_live=G_{J+1}(c,z) is recomputed with the original seed.

    ``regression_weight`` > 0 adds DMD's paired regression in local form, E||B_live - sg A||^2 for the
    same seed, whose zero is G_{J+1} = T_J o G_J at every J, i.e. G_K = L_0. The design notes omit it (0).
    """
    live = generator(network, config, observations, pair['noise'], pair['index'] + 1, params)
    surrogate = (live * direction).sum(-1).mean()
    regression = jnp.square(live - pair['teacher']).sum(-1).mean()
    loss = surrogate + config['regression_weight'] * regression
    return loss, {'actor/surrogate': surrogate, 'actor/regression': regression,
                  'actor/direction_norm': jnp.linalg.norm(direction, axis=-1).mean()}


def local_student_step(network, groups, config, observations, pair):
    """Fit n_+ and n_- on the detached blurred pair, then (every ``actor_interval``) step G with the updated scores."""
    network, info = descend(network, 'score', groups['score'],
                            lambda p: score_loss(network, config, observations, pair, p))
    direction = local_direction(network, config, observations, pair)
    active = actor_active(network, config)
    network, actor_info = descend(network, 'actor', groups['actor'],
                                  lambda p: local_actor_loss(network, config, observations, pair, direction, p), active)
    return network, {**info, **actor_info, 'accounting/actor_updates': active.astype(jnp.float32)}


def endpoint_metrics(network, config, observations, noise, actions, params=None):
    raw = network.select('actor')(observations, noise, jnp.ones(noise.shape[:-1] + (1,)), params=params)
    return {'actor/saturation': (jnp.abs(raw) >= 1).mean(),
            'actor/mse': jnp.square(jnp.clip(raw, -1, 1) - actions).mean()}


def paired_correction(step_value, config, observations, pair):
    """C_J = K[U_{J+1}(s',A) - U_{J+1}(s',B)] with one target evaluator for both terms (P5)."""
    destination = pair['index'] + 1
    return config['flow_steps'] * (step_value(observations, pair['teacher'], destination)
                                   - step_value(observations, pair['student'], destination))


def actor_active(network, config, ready=True):
    """The generator steps once every ``actor_interval`` score updates."""
    return ready & (network.step % config['actor_interval'] == 0)


def actor_ema_step(params, config):
    if not config['actor_ema']:
        return params
    return polyak(params, 'modules_actor', 'modules_actor_ema', 1 - config['actor_ema'])


def deployment(agent, observations, key):
    """One generator call G_K(s,z)=clip(g(s,z,1)); the EMA generator is deployed when enabled."""
    noise = jax.random.normal(key, observations.shape[:-1] + (agent.config['action_dim'],))
    params = agent.network.params
    if agent.config['actor_ema']:
        params = {**params, 'modules_actor': params['modules_actor_ema']}
    raw = agent.network.select('actor')(observations, noise, jnp.ones(noise.shape[:-1] + (1,)), params=params)
    return dict(noise=noise, raw_actions=raw, actions=jnp.clip(raw, -1, 1))


def validate(config, name):
    """Checks shared by the four kernels; raise before any parameter exists."""
    if config.get('target_learning', {}).get('mode', 'native') != 'native':
        raise ValueError(f'{name} defines its own value objectives; target_learning.mode must be native')
    if config.get('encoder') is not None:
        raise ValueError(f'{name} has no native encoder; image inputs use the explicit per-network CNN port')
    for key in ('lr', 'guidance_lambda') + tuple(k for k in ('alpha', 'blur_sigma') if k in config):
        if not math.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f'{name} {key} must be finite and positive')
    if 'regression_weight' in config and not (math.isfinite(config['regression_weight'])
                                              and config['regression_weight'] >= 0):
        raise ValueError(f'{name} regression_weight must be finite and non-negative')
    if type(config['flow_steps']) is not int or config['flow_steps'] < 2:
        raise ValueError(f'{name} flow_steps must be an integer >= 2')
    if type(config['time_embed_dim']) is not int or config['time_embed_dim'] < 2 or config['time_embed_dim'] % 2:
        raise ValueError(f'{name} time_embed_dim must be a positive even integer')
    if config['actor_loss_type'] != 'grad' or type(config['use_time_embed']) is not bool:
        raise ValueError(f"{name} copies Q-Flow's gradient-matching teacher: "
                         "actor_loss_type='grad', boolean use_time_embed")
    if config['q_agg'] not in ('mean', 'min'):
        raise ValueError(f"{name} q_agg must be 'mean' or 'min'")
    if not 0 < config['tau'] <= 1:
        raise ValueError(f'{name} target rate tau must lie in (0, 1]')
    if type(config['num_qs']) is not int or config['num_qs'] < 1:
        raise ValueError(f'{name} num_qs must be a positive integer')
    if type(config['actor_interval']) is not int or config['actor_interval'] < 1:
        raise ValueError(f'{name} actor_interval must be a positive integer')
    if 'behavior_pretrain_steps' in config and (type(config['behavior_pretrain_steps']) is not int
                                                or config['behavior_pretrain_steps'] < 0):
        raise ValueError(f'{name} behavior_pretrain_steps must be a nonnegative integer')
    if not 0 <= config['actor_ema'] < 1:
        raise ValueError(f'{name} actor_ema must lie in [0, 1)')


COMMON = dict(lr=3e-4, batch_size=256, actor_hidden_dims=(512,) * 4, value_hidden_dims=(512,) * 4,
              layer_norm=True, actor_layer_norm=False, discount=0.99, tau=0.005, num_qs=2, q_agg='mean',
              flow_steps=10, guidance_lambda=1.0, reward_scale=1.0, use_time_embed=True, time_embed_dim=16,
              actor_loss_type='grad', actor_interval=1, actor_ema=0.0, encoder=None)
LOCAL = dict(blur_sigma=1.0, score_copy_init=True, regression_weight=10.0)    # the local-pair agents 02-04
