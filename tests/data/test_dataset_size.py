"""Dataset-size ablations preserve trajectories, identity, and training RNGs."""
import copy
import json
import pickle

import numpy as np
import pytest

from doublemdp.data import OfflineDataset
from doublemdp.experiments.dataset_size import options, save_selection, select_trajectories
from doublemdp.experiments.preprocessing import prepare_source
from doublemdp.agents.common.chunk import macro_batch


def source():
    n = 200
    obs = np.arange(n, dtype=np.float32)[:, None]
    terminal = (np.arange(n)+1) % 10 == 0
    return OfflineDataset(dict(observations=obs, next_observations=obs+1,
        actions=np.repeat(obs, 2, axis=1), rewards=np.repeat(np.linspace(-1, 1, 20), 10),
        masks=(~terminal).astype(float), terminals=terminal), seed=99)


def config(percent=50, method='fin', **subset):
    return dict(method=method, seed=7, profile='controlled_comparison',
                dataset_subset=dict(percent=percent, **subset), protocol={})


def test_weighted_selection_matches_softmax_without_replacement_and_is_nested():
    raw = source()
    scores = np.repeat(np.linspace(-1, 1, 20), 10).reshape(20, 10).mean(1)
    expected = np.argsort(-(scores+np.random.RandomState(7).gumbel(size=20)))
    small = prepare_source(source(), config(25))
    large = prepare_source(source(), config(50))
    np.testing.assert_array_equal(small.selected_trajectories, np.sort(expected[:5]))
    np.testing.assert_array_equal(large.selected_trajectories, np.sort(expected[:10]))
    assert set(small.dataset_indices) <= set(large.dataset_indices)
    assert len(small) == 50 and len(large) == 100
    assert not np.array_equal(large.dataset_indices, prepare_source(raw, config(50, seed=8)).dataset_indices)


def test_subsets_shared_across_agents_fixed_on_resume_and_fit_only_selected_data(tmp_path):
    raw = source()
    before = pickle.dumps(raw.state_dict())
    global_rng = pickle.dumps(np.random.get_state())
    cfg = config()
    cfg['protocol']['observation_normalization'] = True
    prepared = prepare_source(raw, cfg)
    assert before == pickle.dumps(raw.state_dict())
    assert global_rng == pickle.dumps(np.random.get_state())
    other = prepare_source(source(), dict(cfg, method='rql'))
    np.testing.assert_array_equal(prepared.dataset_indices, other.dataset_indices)
    expected = raw.arrays['observations'][prepared.dataset_indices]
    np.testing.assert_allclose(prepared.obs_stats['mean'], expected.mean(0))
    saved = copy.deepcopy(prepared.state_dict())
    batch = prepared.sample(16)
    restored = prepare_source(source(), cfg)
    restored.load_state_dict(saved)
    np.testing.assert_array_equal(batch['actions'], restored.sample(16)['actions'])
    different = prepare_source(source(), config(25))
    with pytest.raises(ValueError, match='identity changed'):
        different.load_state_dict(saved)
    save_selection(prepared, tmp_path)
    save_selection(restored, tmp_path)
    with np.load(tmp_path/'dataset_subset.npz') as stored:
        np.testing.assert_array_equal(stored['indices'], prepared.dataset_indices)
    manifest = json.loads((tmp_path/'dataset_subset.json').read_text())
    assert manifest['selected_transitions'] == 100 and manifest['seed'] == 7
    with pytest.raises(ValueError, match='indices differ'):
        save_selection(different, tmp_path)


def test_study_aggregates_seeded_subsets_but_never_sizes_or_changed_sources():
    from doublemdp.reporting.study import comparison_identity
    cfg = config()
    other_cfg = dict(cfg, seed=8)
    a, b = prepare_source(source(), cfg), prepare_source(source(), other_cfg)
    assert a.identity != b.identity
    def identity(c, data):
        return comparison_identity(c, dict(data.metadata, arrays_sha256=data.identity))
    assert identity(cfg, a) == identity(other_cfg, b)
    smaller_cfg = config(25)
    assert identity(cfg, a) != identity(smaller_cfg, prepare_source(source(), smaller_cfg))
    different_source = dict(a.metadata, arrays_sha256=a.identity)
    different_source['dataset_subset'] = dict(a.metadata['dataset_subset'], source_identity='changed')
    assert identity(cfg, a) != comparison_identity(cfg, different_source)


def test_whole_episodes_keep_h5_chunks_inside_selected_trajectories():
    prepared = prepare_source(source(), config(25, strategy='uniform'))
    batch = macro_batch(prepared, 64, 5, .99)
    selected = set(prepared.dataset_indices)
    for obs, actions, steps, successor in zip(batch['observations'], batch['actions'],
                                             batch['_chunk_steps'], batch['next_observations']):
        first = int(obs[0])
        assert set(range(first, first+steps)) <= selected
        assert first//10 == (first+steps-1)//10
        np.testing.assert_array_equal(actions.reshape(5, 2)[:steps, 0], np.arange(first, first+steps))
        assert successor[0] == first+steps


def test_full_data_is_identical_and_unequal_lengths_report_actual_fraction():
    original = config(100)
    original.pop('dataset_subset')
    plain = prepare_source(source(), original)
    full = prepare_source(source(), config(100))
    assert plain.identity == full.identity
    assert full.dataset_indices is None
    np.testing.assert_array_equal(plain.sample(32)['actions'], full.sample(32)['actions'])
    starts, ends = np.array([0, 2, 12]), np.array([1, 11, 14])
    result = select_trajectories(starts, ends, None, options(config(50, strategy='uniform')))
    assert result[-1]['selected_trajectories'] == 1
    assert result[-1]['actual_transition_percent'] == pytest.approx(100*len(result[0])/15)


@pytest.mark.parametrize('percent', [0, -1, 101, float('nan'), float('inf'), True])
def test_invalid_percentages_rejected(percent):
    with pytest.raises(ValueError, match='percent'):
        options(config(percent))


def test_goal_resampling_cannot_leak_excluded_rows():
    raw = source()
    raw.metadata['protocol'] = 'goal_conditioned'
    with pytest.raises(ValueError, match='fixed rewards'):
        prepare_source(raw, config())


def test_global_shard_subset_and_fac_cache_use_subset_boundaries():
    from doublemdp.training.fac import FACPreparation
    from doublemdp.agents.common.chunk import macro_candidates
    raw = source()
    children = [OfflineDataset({k: v[a:b] for k, v in raw.arrays.items()})
                for a, b in ((0, 100), (100, 200))]
    class Shards:
        offsets = np.array([0, 100, 200])
        sampling_schedule = 'global_uniform'
        rng, metadata, digest = raw.rng, raw.metadata, raw.digest
        def __len__(self): return len(raw)
        def _open(self, index): return children[index]
        def read(self, indices): return raw.read(indices)
        def state_dict(self): return raw.state_dict()
        def load_state_dict(self, state): raw.load_state_dict(state)
    sharded = Shards()
    prepared = prepare_source(sharded, config(50))
    expected = prepare_source(source(), config(50))
    np.testing.assert_array_equal(prepared.dataset_indices, expected.dataset_indices)
    prepared.prepare_step(100)
    cache = FACPreparation.__new__(FACPreparation)
    cache.dataset, cache.source = prepared, sharded
    cache.horizon, cache.discount, cache.common = 5, .99, True
    indices = np.array([0, 9, 12, 47, 99])
    actual, eligible = cache._candidates(indices)
    wanted, valid = macro_candidates(expected, indices, 5, .99)
    np.testing.assert_array_equal(eligible, valid)
    for key in wanted:
        np.testing.assert_array_equal(actual[key], wanted[key])
    sharded.sampling_schedule = 'source_cyclic'
    with pytest.raises(ValueError, match='native cyclic shards'):
        prepare_source(sharded, dict(config(), profile='native_reproduction'))


def test_native_raw_hdf5_index_mapping_survives_subsampling(tmp_path):
    import h5py
    from doublemdp.benchmarks.hdf5 import D4RLSource
    from doublemdp.experiments.configuration import resolve_config
    path = tmp_path/'data.hdf5'
    n = 200
    with h5py.File(path, 'w') as f:
        for key, values in dict(observations=np.arange(n*2).reshape(n, 2),
                actions=np.zeros((n, 2)), rewards=np.ones(n),
                terminals=(np.arange(n)+1)%20 == 0, timeouts=(np.arange(n)+1)%10 == 0).items():
            f[key] = values
    cfg = resolve_config('iql', 'd4rl:halfcheetah-medium-v2', profile='native_reproduction')['config']
    cfg['dataset_subset'] = dict(percent=50, strategy='uniform', seed=2)
    cfg['protocol'].update(reward_preprocessing='identity', observation_normalization=False)
    raw = D4RLSource('d4rl:halfcheetah-medium-v2', path)
    try:
        prepared = prepare_source(raw, cfg)
        indices = prepared.native_indices[prepared.dataset_indices]
        batch = prepared.read(np.arange(len(prepared)))
        np.testing.assert_array_equal(batch['observations'], raw.file['observations'][:][indices])
        np.testing.assert_array_equal(batch['next_observations'], raw.file['observations'][:][indices+1])
        np.testing.assert_array_equal(np.flatnonzero(batch['terminals']), prepared.episode_ends)
    finally:
        raw.close()
