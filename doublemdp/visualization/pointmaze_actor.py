"""PointMaze maps of the action-space critic signal in each actor objective."""
from contextlib import ExitStack
from html import escape
import json
from pathlib import Path
import os

import numpy as np

from . import pointmaze, pointmaze_diffusion_actor, pointmaze_flow_actor, pointmaze_score_actor


PROVIDERS = {
    **dict.fromkeys(pointmaze_flow_actor.FLOW_ACTOR_METHODS, pointmaze_flow_actor),
    **dict.fromkeys(pointmaze_score_actor.METHODS, pointmaze_score_actor),
    **dict.fromkeys(('rebrac', 'diffusion_ql', 'dac', 'bdpo'), pointmaze_diffusion_actor),
}


def replay_anchors(dataset, agent, method, raw, snapshot, metadata, settings):
    """Match valid training actions/chunks to grid positions in world coordinates."""
    from scipy.spatial import cKDTree
    from doublemdp.benchmarks.common import policy_observation
    from doublemdp.evaluation.bellman import action_protocol, fixed_batch
    horizon, discount = action_protocol(agent, method)
    draws = settings['samples']
    pool = fixed_batch(dataset, max(settings['replay_pool_size'], draws), horizon, discount,
                       settings['seed'], full_chunks=True)
    frame = 2 * (int(snapshot.get('frame_stack', 1)) - 1)
    axes = slice(frame, frame + 2)
    xy = policy_observation(pool['observations'])[:, axes]
    stats = metadata.get('observation_normalization')
    if stats:
        xy = xy * np.asarray(stats['std']).reshape(-1)[axes] + np.asarray(stats['mean']).reshape(-1)[axes]
    # Request ranks as a list to preserve the draws axis when samples=1.
    distances, indices = cKDTree(xy).query(raw[:, axes], k=list(range(1, draws + 1)))
    return dict(replay_actions=pool['actions'][indices], replay_xy=xy[indices],
                replay_distances=distances, replay_indices=pool['source_indices'][indices])


def _open_replay(config, stack):
    # Training lends its live prepared source. Standalone checkpoint evaluations
    # also support reconstructing the same preprocessing and dataset-size subset.
    from doublemdp.training.runner import load_source
    from doublemdp.experiments.preprocessing import PreparedSource, prepare_source
    from doublemdp.registry import PROTOCOLS
    dataset, env, _ = load_source(config)
    if hasattr(dataset, 'close'):
        stack.callback(dataset.close)
    if env is not None:
        stack.callback(env.close)
    prepared = (config.get('profile') in PROTOCOLS or 'preprocessing_profile' in config
                or config.get('dataset_subset', {}).get('percent', 100) < 100)
    if hasattr(dataset, 'freeze_preprocessing'):
        dataset.freeze_preprocessing()
    return prepare_source(dataset, config) if prepared and not isinstance(dataset, PreparedSource) else dataset


def sample_signals(provider, method, base, observations, settings, anchors, *, training_batch_size=None):
    """Evaluate bounded blocks with fixed draws, then apply any stopped batch scale."""
    count = len(observations)
    draws = settings['samples']
    seed = settings['seed']
    rng = np.random.RandomState(seed)
    keys = rng.randint(0, 2**32, size=(count, draws, 2), dtype=np.uint32)
    width = min(count, settings['batch_size'])
    parts = {}
    kwargs = {'seed': seed} if method == 'diffusion_ql' else {}
    if provider is pointmaze_score_actor:
        kwargs['training_batch_size'] = training_batch_size
    for start in range(0, count, width):
        # Padding reuses compiled shapes. Discard padded rows before any reduction.
        rows = np.minimum(np.arange(start, start + width), count - 1)
        size = min(width, count - start)
        result = provider.sample_probe(method, base, observations[rows], keys[rows],
                                       None if anchors is None else anchors[rows], **kwargs)
        for name, array in result.items():
            parts.setdefault(name, []).append(np.asarray(array)[:size])
    combined = {name: np.concatenate(blocks) for name, blocks in parts.items()}
    normalizer = combined.pop('normalizer', None)
    if normalizer is not None:
        # Native objectives stop gradients through this group statistic. The
        # diagnostic batch comprises all valid spatial rows and independent draws.
        scale = np.mean(normalizer, axis=(0, 1), dtype=np.float64)
        if np.any(scale == 0):
            return None
        combined['gradients'] = combined['gradients'] / np.asarray(scale, np.float32).reshape(-1, 1)
    if not all(np.isfinite(array).all() for array in combined.values()):
        raise FloatingPointError(f'Nonfinite {method} PointMaze actor signal')
    # Per-draw panel arrays follow the existing numeric layout [panel, position, draw, ...].
    samples = {name: np.moveaxis(array, 2, 0) for name, array in combined.items()}
    if normalizer is not None:
        samples.update(normalizer=normalizer, normalization_scale=scale)
    samples['sample_keys'] = keys
    return samples


def _gallery(root):
    body = ["<!doctype html><meta charset='utf-8'><title>PointMaze actor updates</title>",
            '<h1>PointMaze actor updates by checkpoint</h1>']
    for path in sorted(root.glob('step_*/metadata.json'), reverse=True):
        record = json.loads(path.read_text())
        folder = escape(path.parent.name)
        body.append(f'<h2><a href="{folder}/index.html">{escape(record["method"])} · update {record["step"]:,}</a></h2>')
        body.append(f'<p>{escape(record["gradient"])}</p>')
        for panel, name in zip(record['panels'], record['files']['heatmaps']):
            body.append(f'<a href="{folder}/{name}"><img loading="lazy" width="320" src="{folder}/{name}" alt="{escape(panel)}"></a>')
    temp = root / '.index.html.tmp'
    temp.write_text('\n'.join(body))
    os.replace(temp, root / 'index.html')


def _write(actor, base, method, spec, spatial, config, metadata, settings, step, dataset):
    from doublemdp.logging import write_json
    snapshot, x, y, free, raw, observations = spatial
    anchors = {}
    if spec['replay']:
        from doublemdp.evaluation.bellman import NoEligibleChunks
        with ExitStack() as stack:
            source = dataset if dataset is not None else _open_replay(config, stack)
            try:
                anchors = replay_anchors(source, actor, config['method'], raw, snapshot, metadata, settings)
            except NoEligibleChunks as exc:
                return dict(status='unavailable', reason=str(exc))
    sampled = sample_signals(PROVIDERS[method], method, base, observations, settings, anchors.get('replay_actions'),
                             training_batch_size=config.get('batch_size'))
    if sampled is None:
        return dict(status='undefined', reason='The stopped mean absolute Q denominator is zero.')
    q = sampled.pop('values')
    g = sampled.pop('gradients')
    panels = spec['panels']
    if g.shape[:3] != q.shape or g.shape[-1] < 2 or len(panels) != len(q):
        raise ValueError(f'Unexpected {method} PointMaze actor-probe dimensions {g.shape}, {q.shape}')
    values = np.full((len(panels), *free.shape), np.nan, np.float32)
    vectors = np.full((*values.shape, 2), np.nan, np.float32)
    values[:, free] = q.mean(axis=2)
    vectors[:, free] = g[..., :2].mean(axis=2)
    root = Path(config['output']) / 'visualization' / 'pointmaze' / 'actor_update'
    output = root / f'step_{int(step):09d}'
    output.mkdir(parents=True, exist_ok=True)
    names = [f'panel_{i}.png' for i in range(len(panels))]
    titles = [f'{method} · update {step:,}\n{panel}' for panel in panels]
    images, low, high, reference, arrow_scale = pointmaze.render_maps(
        output, x, y, free, snapshot, settings, values, vectors, names, titles,
        'Actor-objective critic value', f"signal on {spec['coordinate']}")
    temp = output / '.values.tmp.npz'
    np.savez_compressed(temp, x=x, y=y, free_mask=free, times=spec['times'], values=values,
                        gradients=vectors, q_samples=q, action_gradients=g, observations=observations,
                        raw_observations=raw, maze_map=snapshot['maze_map'], **sampled, **anchors)
    os.replace(temp, output/'values.npz')
    manifest = dict(spec, schema_version=1, method=method, step=int(step),
                    task=config.get('data', {}).get('id') or metadata.get('spec_id'),
                    checkpoint=config.get('checkpoint_reference'), config_reference=config.get('config_reference'),
                    settings=settings, evaluation_seed=int(config.get('evaluation_seed', 20261102)),
                    maze=snapshot, color_limits=[low, high], arrow_scale=arrow_scale, reference_norm=reference,
                    grid_axes=['panel', 'world_y', 'world_x'], arrow_coordinates=[0, 1],
                    sample_axes=['panel', 'free_position', 'draw', 'joint_action_coordinate (vector fields)'],
                    normalization_scale=sampled.get('normalization_scale'),
                    files=dict(data='values.npz', heatmaps=names))
    write_json(output/'metadata.json', manifest)
    page = ["<!doctype html><meta charset='utf-8'><title>PointMaze actor update</title>",
            f'<h1>{escape(method)} · update {step:,}</h1>',
            f'<p>Color shows {escape(spec["value"])}<br>Red arrows show {escape(spec["gradient"])}</p>',
            '<p><a href="../index.html">All checkpoints</a> · <a href="values.npz">Numeric samples</a> · <a href="metadata.json">Settings</a></p>']
    for panel, name in zip(panels, names):
        page.append(f'<a href="{name}"><img style="max-width:33%" src="{name}" alt="{escape(panel)}"></a>')
    (output/'index.html').write_text('\n'.join(page))
    _gallery(root)
    return dict(directory=str(output), index=str(output/'index.html'), gallery=str(root/'index.html'),
                heatmaps=images, data=str(output/'values.npz'), metadata=str(output/'metadata.json'))


def write_diagnostics(agent, config, metadata, step, env, dataset=None):
    """Produce all active spatial diagnostics with one held-out simulator reset."""
    method = config.get('method')
    if method not in PROVIDERS or not pointmaze.state_pointmaze(config, metadata):
        return {}
    settings = pointmaze.options(config)
    base = agent.base if getattr(agent, 'chunk_port', False) else agent
    if method == 'qflow' and getattr(base, 'method', None) == 'qflow_advanced':
        method = 'qflow_advanced'
    spec = PROVIDERS[method].probe_spec(method, base) if settings['actor_updates'] else None
    inner = pointmaze.enabled(config, metadata)
    if spec is None and not inner:
        return {}
    spatial = pointmaze.spatial_grid(config, metadata, env, settings)
    result = {}
    if spec is not None:
        result['pointmaze_actor_gradients'] = _write(
            agent, base, method, spec, spatial, config, metadata, settings, step, dataset)
        if not inner and 'gallery' in result['pointmaze_actor_gradients']:
            # Use the same top-level entry point for every plotted method.
            root = Path(config['output']) / 'visualization' / 'pointmaze'
            (root/'index.html').write_text(
                f"<!doctype html><meta charset='utf-8'><title>{escape(method)} PointMaze</title>"
                f'<h1>{escape(method)} PointMaze</h1><a href="actor_update/index.html">'
                'Actor-update values and gradients by checkpoint</a>')
    if inner:
        result['pointmaze_value_heatmaps'] = pointmaze.write_pointmaze_heatmaps(
            agent, config, metadata, step, env, spatial=spatial)
    return result
