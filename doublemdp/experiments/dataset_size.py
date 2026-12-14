"""Fixed whole-trajectory subsets for offline dataset-size ablations."""
import math


DEFAULTS = dict(percent=100., strategy='reward_softmax', seed=None)


def options(config):
    supplied = config.get('dataset_subset', {})
    if not isinstance(supplied, dict) or set(supplied) - DEFAULTS.keys():
        raise ValueError('dataset_subset accepts percent, strategy, seed')
    result = dict(DEFAULTS, **supplied)
    percent = result['percent']
    if type(percent) not in (int, float) or not math.isfinite(percent) or not 0 < percent <= 100:
        raise ValueError('dataset_subset.percent must be in (0, 100]')
    if result['strategy'] not in ('reward_softmax', 'uniform'):
        raise ValueError('dataset_subset.strategy must be reward_softmax or uniform')
    seed = config.get('seed', 0) if result['seed'] is None else result['seed']
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('dataset_subset.seed must be null or an unsigned 32-bit integer')
    result['seed'] = seed
    return result


def select_trajectories(starts, ends, read, settings):
    """One weighted random ordering gives nested subsets at every percentage.

    Gumbel ranking samples without replacement with weights exp(mean reward).
    Keep complete trajectories in source order after selecting the prefix.
    Rewards are read before method-specific normalization or scaling.
    """
    import hashlib
    import numpy as np
    starts, ends = np.asarray(starts, np.int64), np.asarray(ends, np.int64)
    if (starts.ndim != 1 or not len(starts) or starts.shape != ends.shape
            or starts[0] != 0 or np.any(ends < starts)
            or not np.array_equal(starts[1:], ends[:-1]+1)):
        raise ValueError('Dataset subsampling requires contiguous complete episode boundaries')
    lengths = ends-starts+1
    count = max(1, int(len(starts)*settings['percent']/100))
    scores = np.zeros(len(starts), np.float64)
    if settings['strategy'] == 'reward_softmax':
        for first in range(0, int(ends[-1])+1, 1024):
            indices = np.arange(first, min(first+1024, int(ends[-1])+1))
            rewards = np.asarray(read(indices)['rewards'], np.float64).reshape(-1)
            if not np.isfinite(rewards).all():
                raise ValueError('Nonfinite rewards in trajectory subset scores')
            np.add.at(scores, np.searchsorted(ends, indices), rewards)
        scores /= lengths
    rng = np.random.RandomState(settings['seed'])
    order = np.argsort(-(scores+rng.gumbel(size=len(starts))), kind='stable')
    selected = np.sort(order[:count])
    indices = np.concatenate([np.arange(starts[i], ends[i]+1) for i in selected])
    new_ends = np.cumsum(lengths[selected])-1
    record = dict(version=1, **settings, unit='whole_trajectories',
        total_trajectories=len(starts), selected_trajectories=count,
        total_transitions=int(ends[-1])+1, selected_transitions=len(indices),
        actual_transition_percent=100*len(indices)/(int(ends[-1])+1),
        index_space='logical training-source rows after native filtering, before subset and IDQL split',
        indices_sha256=hashlib.sha256(indices.tobytes()).hexdigest(),
        selected_trajectories_sha256=hashlib.sha256(selected.tobytes()).hexdigest(),
        scoring=('mean source reward before method-specific transforms; softmax temperature 1'
                 if settings['strategy']=='reward_softmax' else 'uniform trajectory weights'),
        selection='seeded Gumbel ordering without replacement; nested percentages; retained source order')
    return indices, selected, scores[selected], new_ends, record


def save_selection(prepared, output):
    """Persist logical source-index membership, with resume-time verification."""
    import json
    import os
    from pathlib import Path
    import numpy as np
    from doublemdp.logging import write_json
    if prepared.dataset_indices is None:
        return
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    path = output/'dataset_subset.npz'
    manifest = output/'dataset_subset.json'
    arrays = dict(indices=prepared.dataset_indices,
                  trajectory_ids=prepared.selected_trajectories,
                  trajectory_scores=prepared.selected_scores)
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if set(saved.files) != set(arrays) or any(not np.array_equal(saved[k], v) for k, v in arrays.items()):
                raise ValueError('Saved dataset subset indices differ from this run')
        if manifest.exists() and json.loads(manifest.read_text()) != prepared.metadata['dataset_subset']:
            raise ValueError('Saved dataset subset protocol differs from this run')
    else:
        temporary = output/'.dataset_subset.tmp.npz'
        np.savez_compressed(temporary, **arrays)
        os.replace(temporary, path)
    write_json(manifest, prepared.metadata['dataset_subset'])
