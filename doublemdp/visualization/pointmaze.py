"""Spatial inner-value slices on the actual OGBench pointmaze map.

Diagnostic keys are fixed across checkpoints, separate from training and
rollout RNGs. The three times follow the deployed ODE, including best-of-N
selection, regardless of the chain used to construct training targets.
"""
from functools import lru_cache
from pathlib import Path
import html
import json
import os

import numpy as np

TIMES = (0., .5, 1.)
METHODS = ('fin', 'qflow', 'rql')
LABELS = dict(fin='FIN', qflow='Q-Flow', qflow_advanced='Q-Flow advanced', rql='RQL')
DEFAULTS = dict(enabled=True, resolution=64, samples=8, batch_size=128, seed=None,
                gradient_arrows=True, gradient_stride=1, actor_updates=True, replay_pool_size=4096)


def state_pointmaze(config, metadata):
    task = config.get('data', {}).get('id') or metadata.get('spec_id', '')
    modality = config.get('data', {}).get('modality', metadata.get('modality', 'state'))
    return (task.startswith('ogbench:pointmaze-')
            and modality != 'image' and bool(config.get('output'))
            and config.get('visualization', {}).get('pointmaze', {}).get('enabled', True))


def enabled(config, metadata):
    return config.get('method') in METHODS and state_pointmaze(config, metadata)


def options(config):
    overrides = config.get('visualization', {}).get('pointmaze', {})
    if not isinstance(overrides, dict) or set(overrides) - DEFAULTS.keys():
        raise ValueError('visualization.pointmaze accepts ' + ', '.join(DEFAULTS))
    result = dict(DEFAULTS, **overrides)
    for key in ('enabled', 'gradient_arrows', 'actor_updates'):
        if type(result[key]) is not bool:
            raise ValueError(f'visualization.pointmaze.{key} must be boolean')
    for key in ('resolution', 'samples', 'batch_size', 'gradient_stride', 'replay_pool_size'):
        if type(result[key]) is not int or result[key] < (2 if key == 'resolution' else 1):
            raise ValueError(f'visualization.pointmaze.{key} must be a positive integer (resolution >= 2)')
    if result['seed'] is None:
        result['seed'] = config.get('evaluation_seed', 20261102)
    if type(result['seed']) is not int or not 0 <= result['seed'] < 2**32:
        raise ValueError('visualization.pointmaze.seed must be an unsigned 32-bit integer')
    return result


def _extent(snapshot):
    rows, columns = np.shape(snapshot['maze_map'])
    unit = float(snapshot['maze_unit'])
    ox, oy = snapshot['offset_xy']
    return (-ox-unit/2, (columns-.5)*unit-ox, -oy-unit/2, (rows-.5)*unit-oy)


def grid(snapshot, resolution):
    """Free, collision-valid world coordinates and their legitimate policy inputs."""
    maze = np.asarray(snapshot['maze_map'])
    unit = float(snapshot['maze_unit'])
    ox, oy = np.asarray(snapshot['offset_xy'])
    left, right, bottom, top = _extent(snapshot)
    x = left + (np.arange(resolution)+.5)*(right-left)/resolution
    y = bottom + (np.arange(resolution)+.5)*(top-bottom)/resolution
    xx, yy = np.meshgrid(x, y)
    xy = np.stack([xx, yy], -1)
    free = np.ones(xx.shape, bool)
    radius = float(snapshot.get('point_radius', 0.))
    # Distance to each wall rectangle also excludes overlapping point bodies.
    for row, col in np.argwhere(maze == 1):
        distance = np.maximum(np.abs(xy - [col*unit-ox, row*unit-oy])-unit/2, 0.)
        free &= np.sum(distance**2, axis=-1) > radius**2
    if not np.any(free):
        raise ValueError('Pointmaze heatmap resolution yields no collision-free positions')
    state = np.tile(xy[free].astype(np.float32), (1, int(snapshot.get('frame_stack', 1))))
    if snapshot.get('goal_conditioned', False):
        goal = np.asarray(snapshot['goal_observation'], np.float32).reshape(1, -1)
        state = np.concatenate([state, np.repeat(goal, len(state), axis=0)], axis=-1)
    return x, y, free, state


def _base_and_method(agent):
    base = agent.base if getattr(agent, 'chunk_port', False) else agent
    return base, getattr(base, 'method', base.config.get('agent_name'))


@lru_cache(maxsize=4)
def _sampler(method):
    """Cache the compiled function, passing updated weights as dynamic inputs."""
    import jax
    import jax.numpy as jnp

    def one(native, observation, key):
        cfg = native.config
        ranked = method in ('fin', 'qflow_advanced')
        count, steps = cfg['best_of_n'] if ranked else 1, cfg['flow_steps']
        dimension = cfg['action_dim']
        if ranked and cfg['action_chunking']:
            dimension *= cfg['horizon_length']
        obs = jnp.repeat(observation[None], count, axis=0)
        # Preserve each deployed sampler's split key and literal noise shape.
        if method == 'qflow':
            initial = jax.random.normal(jax.random.split(key)[0], (dimension,))[None]
        elif method == 'rql':
            initial = jax.random.normal(jax.random.split(key)[1], (1, dimension))
        else:
            initial = jax.random.normal(key, (count, dimension))

        def advance(carry, index):
            x, middle = carry
            time = jnp.full(x.shape[:-1]+(1,), index/steps)
            if method == 'rql':
                velocity = native.network.select('target_actor')(jnp.concatenate([obs, x, time], -1)).mode()
            else:
                actor = 'actor_flow' if method == 'fin' else 'actor_bc_flow'
                velocity = native.network.select(actor)(obs, x, time, is_encoded=method != 'qflow')
            # Dense output within the existing Euler segment: odd flow_steps
            # still give exactly t=.5 without changing the endpoint policy.
            middle = jnp.where(index == steps//2, x + (.5-index/steps)*velocity, middle)
            return (x+velocity/steps, middle), None

        (endpoint, middle), _ = jax.lax.scan(advance, (initial, initial), jnp.arange(steps))
        endpoint = jnp.clip(endpoint, -1., 1.)
        selected = jnp.argmax(native.network.select('critic')(obs, endpoint).mean(0)) if ranked else 0
        actions = jnp.stack([initial[selected], middle[selected], endpoint[selected]])
        times = jnp.asarray(TIMES, dtype=actions.dtype)[:, None]
        states = jnp.repeat(observation[None], 3, axis=0)

        def value_sum(action_inputs):
            if method == 'rql':
                heads = native.network.select('value')(jnp.concatenate([states, action_inputs, times], -1))
            elif method in ('qflow', 'qflow_advanced'):
                heads = native.network.select('tc_critic')(states, action_inputs, native._get_time_features(times))
            else:
                heads = native.network.select('critic')(states, action_inputs, times)
            values = heads if heads.ndim == 1 else heads.mean(0)
            # Each time is an independent critic query. Sum, rather than mean,
            # preserves each query's gradient magnitude across the time axis.
            return values.sum(), values

        # Differentiate the sampled action input, holding state/time fixed.
        # This excludes the ODE, best-of-N, and endpoint-clipping Jacobians;
        # at k=1 the derivative is evaluated directly at the clipped action.
        (_, values), gradients = jax.value_and_grad(value_sum, has_aux=True)(jax.lax.stop_gradient(actions))
        return actions, values, gradients

    return jax.jit(jax.vmap(jax.vmap(one, in_axes=(None, None, 0)), in_axes=(None, 0, 0)))


def sample_values(agent, observations, *, seed, samples=8, batch_size=128):
    """Online inner values and action derivatives on identical deployed paths.

    Full chunk gradients are retained per draw; the two-dimensional displayed
    vector averages the first primitive action's x/y partial derivatives.
    """
    import jax
    import jax.numpy as jnp
    base, method = _base_and_method(agent)
    observations = np.asarray(observations, np.float32)
    shape = getattr(base, 'observation_shape', observations.shape[1:])
    if method not in LABELS or observations.ndim != 2 or tuple(observations.shape[1:]) != shape:
        raise ValueError('Pointmaze value slices require FIN, Q-Flow or RQL and matching state observations')
    native = base if method == 'rql' else base.native
    if not len(observations) or samples < 1 or batch_size < 1:
        raise ValueError('Pointmaze value slices require observations, samples and a positive batch size')
    master = jax.random.PRNGKey(seed)
    keys = jax.vmap(lambda row: jax.random.split(jax.random.fold_in(master, row), samples))(
        jnp.arange(len(observations), dtype=jnp.uint32))
    actions, values, gradients = [], [], []
    for start in range(0, len(observations), batch_size):
        block = observations[start:start+batch_size]
        block_keys = keys[start:start+batch_size]
        length = len(block)
        # Fixed shape avoids recompiling the last short spatial block.
        if length < batch_size:
            block = np.pad(block, ((0, batch_size-length), (0, 0)), mode='edge')
            block_keys = jnp.pad(block_keys, ((0, batch_size-length), (0, 0), (0, 0)), mode='edge')
        a, q, g = _sampler(method)(native, jnp.asarray(block), block_keys)
        actions.append(np.asarray(a)[:length]); values.append(np.asarray(q)[:length])
        gradients.append(np.asarray(g)[:length])
    # Sampler axes are [state, independent draw, time, (action coordinate)].
    actions = np.concatenate(actions).transpose(2, 0, 1, 3)
    q = np.concatenate(values).transpose(2, 0, 1)
    action_gradients = np.concatenate(gradients).transpose(2, 0, 1, 3)
    if action_gradients.shape[-1] < 2:
        raise ValueError('Pointmaze value gradients require two-dimensional primitive actions')
    if not all(np.isfinite(a).all() for a in (actions, q, action_gradients)):
        raise FloatingPointError('Nonfinite spatial actions, inner values, or action gradients')
    error = q.std(axis=-1, ddof=1)/np.sqrt(samples) if samples > 1 else np.zeros(q.shape[:-1])
    first_action = action_gradients[..., :2]
    gradient_error = (first_action.std(axis=-2, ddof=1)/np.sqrt(samples)
                      if samples > 1 else np.zeros(first_action.shape[:-2]+(2,)))
    return dict(times=np.asarray(TIMES), values=q.mean(-1), value_se=error,
                q_samples=q, actions=actions, sample_keys=np.asarray(keys),
                action_gradients=action_gradients, gradients=first_action.mean(-2), gradient_se=gradient_error)


def _gallery(root, label):
    page = [f"<!doctype html><meta charset='utf-8'><title>{label} pointmaze values</title>",
            '<style>body{font:16px sans-serif;max-width:1500px;margin:auto}.maps{display:flex}img{width:33.33%}</style>',
            f'<h1>{label} pointmaze inner values</h1><p>Online inner-value ensemble mean, averaged over deployed ODE policy draws. '
            'k=0: Gaussian noise; k=1: generated action. Each checkpoint uses one shared color scale across its three maps. '
            'Where present, red arrows show the mean action-value gradient for the first action, '
            'with one shared arrow scale across that checkpoint.</p>']
    if (root/'actor_update'/'index.html').is_file():
        page.append('<p><a href="actor_update/index.html">Actor-update values and gradients by checkpoint</a></p>')
    for manifest in sorted(root.glob('step_*/metadata.json'), reverse=True):
        metadata = json.loads(manifest.read_text())
        folder = html.escape(manifest.parent.name)
        page.append(f'<h2><a href="{folder}/index.html">Update {metadata["step"]}</a></h2><div class="maps">')
        for name in ('k_0.png', 'k_0.5.png', 'k_1.png'):
            page.append(f'<img loading="lazy" src="{folder}/{name}" alt="{name}">')
        page.append('</div>')
    temporary = root / '.index.html.tmp'
    temporary.write_text('\n'.join(page))
    os.replace(temporary, root/'index.html')


def render_maps(output, x, y, free, snapshot, settings, values, gradients, names, titles, color_label, arrow_unit):
    extent = _extent(snapshot)
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.patches import Rectangle
    low, high = float(np.nanmin(values)), float(np.nanmax(values))
    if low == high:
        low, high = low-1e-6, high+1e-6
    xx, yy = np.meshgrid(x, y)
    arrow_mask = np.zeros_like(free)
    stride = settings['gradient_stride']
    arrow_mask[::stride, ::stride] = free[::stride, ::stride]
    # A single linear scale preserves relative magnitudes across all three
    # times. Raw gradients in the NPZ are never normalized or display-clipped.
    gradient_norms = np.linalg.norm(gradients[:, free].astype(np.float64), axis=-1)
    nonzero_norms = gradient_norms[gradient_norms > 0]
    gradient_reference = float(np.percentile(nonzero_norms, 95)) if nonzero_norms.size else 0.
    arrow_length = .8 * min(x[1]-x[0], y[1]-y[0]) * stride
    arrow_scale = gradient_reference/arrow_length if gradient_reference > 0 else 1.
    images = []
    for index, (name, title) in enumerate(zip(names, titles)):
        figure = Figure(figsize=(7, 6), layout='constrained')
        FigureCanvasAgg(figure)
        ax = figure.add_subplot(111)
        heat = ax.imshow(values[index], origin='lower', extent=extent, cmap='viridis', vmin=low, vmax=high, interpolation='nearest')
        ax.set_facecolor('#dadada')
        unit = snapshot['maze_unit']; ox, oy = snapshot['offset_xy']
        for row, col in np.argwhere(np.asarray(snapshot['maze_map']) == 1):
            ax.add_patch(Rectangle((col*unit-ox-unit/2, row*unit-oy-unit/2), unit, unit, facecolor='#333333', edgecolor='#555555', lw=.4))
        if settings['gradient_arrows'] and np.any(arrow_mask):
            g = gradients[index, arrow_mask]
            arrows = ax.quiver(xx[arrow_mask], yy[arrow_mask], g[:, 0], g[:, 1],
                color='red', angles='xy', scale_units='xy', scale=arrow_scale,
                pivot='mid', width=.002, minlength=0, zorder=3)
            if gradient_reference > 0:
                ax.quiverkey(arrows, .04, 1.015, gradient_reference/2,
                    f'{gradient_reference/2:.2g} {arrow_unit}', labelpos='E',
                    coordinates='axes', color='red', fontproperties={'size': 8})
        goal = snapshot.get('goal_xy')
        if goal is not None:
            ax.scatter(*goal, marker='*', c='white', edgecolors='black', s=140, label='Goal')
            ax.legend(loc='upper right')
        ax.set(xlabel='World x', ylabel='World y', xlim=extent[:2], ylim=extent[2:], aspect='equal')
        ax.set_title(title, pad=24 if settings['gradient_arrows'] else 6)
        figure.colorbar(heat, ax=ax, label=color_label)
        temporary = output/('.'+name)
        figure.savefig(temporary, dpi=150, format='png')
        os.replace(temporary, output/name)
        images.append(str(output/name))
        figure.clear()
    return images, low, high, gradient_reference, arrow_scale


def spatial_grid(config, metadata, env, settings):
    from doublemdp.benchmarks.pointmaze import pointmaze_snapshot
    from doublemdp.evaluation.runner import _isolated_evaluation_rng, _observation_transform
    # Reset selects the first held-out episode's goal. Its RNG scope is separate
    # from rollout seeds, plot draws and the training sampler.
    evaluation_seed = int(config.get('evaluation_seed', 20261102))
    with _isolated_evaluation_rng(env, evaluation_seed):
        env.reset(seed=evaluation_seed)
        snapshot = pointmaze_snapshot(env)
    x, y, free, raw = grid(snapshot, settings['resolution'])
    observations = _observation_transform(raw, metadata).astype(np.float32)
    return snapshot, x, y, free, raw, observations


def write_pointmaze_heatmaps(agent, config, metadata, step, env, *, spatial=None):
    if not enabled(config, metadata):
        return None
    base, method = _base_and_method(agent)
    label = LABELS[method]
    settings = options(config)
    from doublemdp.logging import write_json
    evaluation_seed = int(config.get('evaluation_seed', 20261102))
    snapshot, x, y, free, raw, observations = spatial or spatial_grid(config, metadata, env, settings)
    sampled = sample_values(agent, observations, seed=settings['seed'], samples=settings['samples'], batch_size=settings['batch_size'])
    values = np.full((3, len(y), len(x)), np.nan, np.float32)
    errors = np.full_like(values, np.nan)
    values[:, free], errors[:, free] = sampled['values'], sampled['value_se']
    gradients = np.full(values.shape+(2,), np.nan, np.float32)
    gradient_errors = np.full_like(gradients, np.nan)
    gradients[:, free], gradient_errors[:, free] = sampled['gradients'], sampled['gradient_se']
    root = Path(config['output'])/'visualization'/'pointmaze'
    output = root/f'step_{int(step):09d}'
    output.mkdir(parents=True, exist_ok=True)
    extent = _extent(snapshot)
    temporary = output/'.values.tmp.npz'
    np.savez_compressed(temporary, x=x, y=y, free_mask=free, values=values, value_se=errors,
        times=sampled['times'], raw_observations=raw, observations=observations,
        actions=sampled['actions'], q_samples=sampled['q_samples'], sample_keys=sampled['sample_keys'],
        action_gradients=sampled['action_gradients'], gradients=gradients, gradient_se=gradient_errors,
        maze_map=snapshot['maze_map'], goal_xy=snapshot['goal_xy'], extent=np.asarray(extent))
    os.replace(temporary, output/'values.npz')

    titles = [f'{label} · update {int(step):,} · k={t:g}\nMean V(s, aᵏ, k) · {settings["samples"]} policy draws per point' for t in TIMES]
    images, low, high, gradient_reference, arrow_scale = render_maps(
        output, x, y, free, snapshot, settings, values, gradients, [f'k_{t:g}.png' for t in TIMES],
        titles, 'Current inner value (ensemble mean)', 'value / action unit')
    stride = settings['gradient_stride']
    ranked = method in ('fin', 'qflow_advanced')
    actor = 'target_actor' if method == 'rql' else 'actor_flow' if method == 'fin' else 'actor_bc_flow'
    critic = 'value' if method == 'rql' else 'critic' if method == 'fin' else 'tc_critic'
    horizon = agent.horizon if getattr(agent, 'chunk_port', False) else base.config['h'] if method == 'rql' else base.action_chunk_length
    manifest = dict(schema_version=2, method=config['method'], source_variant=method,
        task=config.get('data', {}).get('id', metadata.get('spec_id')),
        step=int(step), training_seed=config.get('seed'), checkpoint=config.get('checkpoint_reference'),
        config_reference=config.get('config_reference'), times=list(TIMES), settings=settings,
        value='online inner-value ensemble mean, then Monte Carlo mean over policy draws',
        value_network=critic, actor_network=actor,
        gradient=dict(quantity='partial derivative of online inner-value ensemble mean with respect to sampled action at fixed state and flow time',
            action_coordinates=[0, 1], action_selection='first primitive action in flattened chunk; other actions held fixed',
            reduction='Monte Carlo mean of per-draw gradient vectors',
            includes_policy_jacobian=False, includes_clipping_jacobian=False,
            endpoint='direct critic derivative at clipped endpoint action',
            arrow_color='red', arrows_enabled=settings['gradient_arrows'], arrow_stride=stride,
            arrow_scale=arrow_scale, reference_norm=gradient_reference,
            scale='shared linear scale across three times within checkpoint; 95th percentile nonzero norm has length 0.8 grid spacings times stride; no magnitude clipping',
            sample_axes=['time', 'free_position', 'policy_draw', 'flattened_action_coordinate'],
            grid_axes=['time', 'y', 'x', 'first_action_coordinate']),
        policy=('current EMA actor ODE' if method == 'rql' else 'current actor ODE') +
            ('; native endpoint mean-Q best-of-N selection shared by all three times' if ranked else '; single candidate per draw'),
        intermediate_clipping=False, endpoint_clipping=[-1, 1], half_time='Euler dense output; native steps/endpoints unchanged',
        action_chunk_length=int(horizon), action_coordinates=int(sampled['actions'].shape[-1]),
        flow_steps=int(base.config['flow_steps']), best_of_n=int(base.config['best_of_n']) if ranked else 1,
        noise='fixed fold_in(seed, spatial row), split by draw; independent of training and rollout RNG',
        evaluation_seed=evaluation_seed, observation_normalization=metadata.get('observation_normalization'),
        maze=snapshot, color_limits=[low, high], color_scale='shared across three times within each checkpoint',
        files=dict(heatmaps=[Path(p).name for p in images], data='values.npz'))
    write_json(output/'metadata.json', manifest)
    page = f"<!doctype html><meta charset='utf-8'><title>{label} pointmaze values</title><style>img{{max-width:33%;}}body{{font:16px sans-serif}}</style>"
    page += f'<h1>{label} pointmaze · update {int(step):,}</h1><p>k=0: noise; k=1: generated action. '
    page += 'Online inner-value ensemble mean, averaged over policy draws. Gray: excluded positions; dark: walls.</p>'
    if settings['gradient_arrows']:
        page += '<p>Red arrows: mean partial derivative of value with respect to the first action’s (x, y) coordinates, '
        page += 'at fixed state and flow time. Arrow lengths share one linear scale across these three maps; '
        page += 'they are not spatial state gradients. Full action gradients are saved in the numeric inputs.</p>'
    page += '<p><a href="../index.html">All checkpoints</a> · <a href="values.npz">Numeric inputs</a> · <a href="metadata.json">Settings and map</a></p>'
    page += ''.join(f'<img src="{Path(path).name}" alt="{label} inner value heatmap">' for path in images)
    (output/'index.html').write_text(page)
    _gallery(root, label)
    return dict(directory=str(output), index=str(output/'index.html'), heatmaps=images,
                data=str(output/'values.npz'), metadata=str(output/'metadata.json'))
