"""Value-side actor-update probes on PointMaze observation/action coordinates.

Each draw uses the online networks at this checkpoint. For actor losses that
use replay interpolation, callers supply a valid flat action (or chunk) for
this state and draw. Report per-example ascent before the minibatch mean.
"""
from functools import lru_cache


FLOW_ACTOR_METHODS = ('fbrac', 'fin', 'rql', 'adjointer', 'shourcut', 'fql', 'fac')
LOCAL = ('fin', 'rql', 'adjointer', 'shourcut')
STUDENT = ('fql', 'fac')


def _fbrac_nodes(steps):
    return tuple(sorted({0, steps // 2, steps - 1}))


def _local_times(method, steps):
    last = 1 - 1 / steps
    # Shourcut samples only dyadic grid points. Its minimum-step branch never
    # starts at time one. Continuous FIN/RQL also admit a partial step at .5.
    middle = (steps // 2) / steps if method == 'shourcut' else .5
    return tuple(sorted({0., middle, last}))


def _local_value_weight(method, cfg):
    if method == 'fin':
        return 1 / cfg['alpha']
    if method == 'shourcut':
        return cfg['small_step_fraction']
    return 1.


def probe_spec(method, base):
    cfg = base.config
    if method == 'fac' and int(base.updates) == 0:
        # The checkpoint can also come from behavior pretraining or density caching.
        return None
    if method == 'fbrac':
        steps = cfg['flow_steps']
        nodes = _fbrac_nodes(steps)
        return dict(times=[i / steps for i in nodes], panels=[f'ODE step {i}/{steps} → {i+1}/{steps}' for i in nodes],
                    value='Mean online Q at the clipped end of the same unranked actor-training ODE draw',
                    gradient='BPTT ascent d(Q/alpha)/dv_i through remaining Euler updates and final clipping',
                    actions='Predicted velocity v_i', coordinate='velocity output', input_latents='Unclipped ODE node x_i', replay=False,
                    velocity_gradient_relation='d(Q/alpha)/dv_i = (1/F) d(Q/alpha)/dx_(i+1).',
                    latent_gradients='BPTT ascent d(Q/alpha)/dx_i at the input node',
                    arrival_times=[(i + 1) / steps for i in nodes],
                    step_indices=list(nodes), actor='online actor_flow', alpha=float(cfg['alpha']))
    if method in LOCAL:
        steps = cfg['flow_steps']
        times = _local_times(method, steps)
        arrivals = [min(1., t + 1 / steps) for t in times]
        return dict(times=list(times), panels=[f'Local step {t:g} → {end:g}' for t, end in zip(times, arrivals)],
                    value='Online mean inner value at the one-step actor endpoint and arrival time',
                    gradient='Ascent w·dt·dV/dy with respect to the predicted velocity, y=x_t+dt·v; valid replay row',
                    actions='Predicted velocity v', coordinate='velocity output', input_latents='(1−t)z+t·a_replay',
                    replay=True, actor='online actor' if method in ('rql', 'adjointer') else 'online actor_flow',
                    objective_coefficient=float(_local_value_weight(method, cfg)), arrival_times=arrivals)
    if method in STUDENT:
        return dict(times=[1.], panels=['One-step actor output'],
                    value='Mean online critic Q(s,clip(u)) at the sampled student output',
                    gradient='Ascent dQ(s,clip(u))/du through training-time clipping at raw actor output u',
                    actions='Unclipped one-step actor output u', coordinate='raw one-step action', input_latents='Gaussian input z', replay=False,
                    actor='online actor_onestep_flow' if method == 'fql' else 'online actor_onestep',
                    normalize_by_mean_abs_q=bool(cfg['normalize_q_loss']))
    raise ValueError(f'Unknown PointMaze flow actor probe: {method}')


def _fbrac(native, obs, noise):
    """Get all discrete adjoints in a single reverse pass of the native Euler path."""
    import jax
    import jax.numpy as jnp
    cfg = native.config
    steps = cfg['flow_steps']
    nodes = jnp.asarray(_fbrac_nodes(steps))
    actor = native.network.select('actor_flow')
    critic = native.network.select('critic')

    def terminal_value(kicks):
        # An additive zero perturbation at each node identifies the discrete
        # BPTT adjoint even at the noise input and pre-clipping terminal node.
        def advance(x, row):
            i, kick = row
            t = jnp.full(x.shape[:-1] + (1,), i / steps)
            velocity = actor(obs, x, t, is_encoded=True)
            return x + velocity / steps + kick, (x, velocity)
        start = noise + kicks[0]
        end, (inputs, velocities) = jax.lax.scan(advance, start, (jnp.arange(steps), kicks[1:]))
        clipped = jnp.clip(end, -1, 1)
        value = critic(obs, clipped).mean()
        return value / cfg['alpha'], (value, inputs[nodes], velocities[nodes], clipped)

    zero = jnp.zeros((steps + 1, *noise.shape), noise.dtype)
    (_, (q, inputs, velocities, end)), dx = jax.value_and_grad(terminal_value, has_aux=True)(zero)
    return dict(values=jnp.broadcast_to(q, nodes.shape), actions=velocities,
                gradients=dx[nodes + 1] / steps, latent_gradients=dx[nodes],
                input_latents=inputs, query_actions=jnp.broadcast_to(end, velocities.shape))


def _local(method, native, obs, noise, replay_action):
    import jax
    import jax.numpy as jnp
    cfg = native.config
    times = jnp.asarray(_local_times(method, cfg['flow_steps']), dtype=noise.dtype)
    dt = jnp.minimum(1 / cfg['flow_steps'], 1 - times)
    x = (1 - times[:, None]) * noise + times[:, None] * replay_action
    states = jnp.broadcast_to(obs, (len(times), *obs.shape))
    if method in ('rql', 'adjointer'):
        inputs = jnp.concatenate((states, x, times[:, None]), -1)
        velocity = native.network.select('actor')(inputs).mode()

        def value(y, t):
            return native.network.select('value')(jnp.concatenate([obs, y, t[None]], -1)).mean()
    else:
        velocity = native.network.select('actor_flow')(states, x, times[:, None])

        def value(y, t):
            return native.network.select('critic')(obs, y, t[None]).mean()

    weight = _local_value_weight(method, cfg)
    y = x + dt[:, None] * velocity
    values, dy = jax.vmap(jax.value_and_grad(value))(y, jnp.minimum(1., times + dt))
    return dict(values=values, actions=velocity, gradients=weight * dt[:, None] * dy,
                input_latents=x, query_actions=y)


def _student(method, native, obs, noise):
    import jax
    import jax.numpy as jnp
    network = native.ac_network if method == 'fac' else native.network
    name = 'actor_onestep' if method == 'fac' else 'actor_onestep_flow'
    raw = network.select(name)(obs, noise)
    def objective(a):
        return network.select('critic')(obs, jnp.clip(a, -1, 1)).mean()
    value, gradient = jax.value_and_grad(objective)(raw)
    result = dict(values=value[None], actions=raw[None], gradients=gradient[None],
                  input_latents=noise[None], query_actions=jnp.clip(raw, -1, 1)[None])
    if native.config['normalize_q_loss']:
        # The loss detaches one scalar shared across the entire minibatch.
        # The caller reduces this across the entire probe, including all blocks.
        result['normalizer'] = jnp.abs(value)
    return result


@lru_cache(maxsize=len(FLOW_ACTOR_METHODS))
def _kernel(method):
    import jax
    def one(native, obs, key, replay_action):
        cfg = native.config
        dim = cfg['action_dim']
        if cfg.get('action_chunking', False):
            dim *= cfg['horizon_length']
        noise = jax.random.normal(key, (dim,))
        if method == 'fbrac':
            return _fbrac(native, obs, noise)
        if method in LOCAL:
            return _local(method, native, obs, noise, replay_action)
        return _student(method, native, obs, noise)
    draws = jax.vmap(one, in_axes=(None, None, 0, 0 if method in LOCAL else None))
    rows = jax.vmap(draws, in_axes=(None, 0, 0, 0 if method in LOCAL else None))
    return jax.jit(rows)


def sample_probe(method, base, observations, keys, replay_actions):
    """Return arrays [spatial row, draw, panel, ...]; caller supplies a padded block."""
    if method not in FLOW_ACTOR_METHODS:
        raise ValueError(f'Unsupported PointMaze flow actor probe: {method}')
    if method in LOCAL and replay_actions is None:
        raise ValueError(f'{method} actor probes require spatially matched replay actions')
    native = base if method in ('rql', 'adjointer') else base.native
    return _kernel(method)(native, observations, keys, replay_actions if method in LOCAL else None)
