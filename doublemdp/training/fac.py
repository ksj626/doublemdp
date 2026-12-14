"""FAC's separate behavior fit and immutable offline density cache.

The AC budget starts only after these phases. Preparation checkpoints include
the data sampler, both optimizers, the cache cursor and its private density RNG.
The source cache pass neither augments images nor advances the agent RNG.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np

from doublemdp.logging import write_json
from doublemdp.sampling import tree_map


def _base(agent):
    return agent.base if getattr(agent, 'chunk_port', False) else agent


def _join(parts):
    if isinstance(parts[0], dict):
        return {key: _join([part[key] for part in parts]) for key in parts[0]}
    return np.concatenate(parts)


class FACPreparation:
    """A resumable, one-operation-at-a-time source preparation state machine."""

    def __init__(self, output, dataset, agent, config, state=None):
        self.output = Path(output) / 'fac'
        self.output.mkdir(exist_ok=True, parents=True)
        self.dataset, self.run_config = dataset, config
        base, cfg = _base(agent), _base(agent).config
        self.horizon = int(agent.horizon) if getattr(agent, 'chunk_port', False) else 1
        self.discount = float(agent.primitive_discount) if self.horizon > 1 else float(cfg['discount'])
        self.common = config.get('profile') == 'controlled_comparison' or config.get('protocol', {}).get('sampling', '').startswith('common_uniform')
        pixels = config.get('data', {}).get('modality') == 'image' or base.observation_spec is not None
        size = len(dataset)
        multiplier = 1 if pixels or size < 100000 else 4 if size < 500000 else 16
        self.bc_batch_size = cfg.get('bc_batch_size')
        if self.bc_batch_size is None:
            self.bc_batch_size = int(config['batch_size']) * multiplier
        self.density_batch_size = cfg.get('density_batch_size')
        if self.density_batch_size is None:
            self.density_batch_size = self.bc_batch_size
        override = cfg.get('bc_pretrain_steps')
        if any(type(value) is not int or value < 1 for value in (self.bc_batch_size, self.density_batch_size)):
            raise ValueError('FAC requires positive BC/density batch sizes and a nonnegative pretraining budget')
        epochs = cfg['epoch_flow_proxy']
        if (override is not None and (type(override) is not int or override < 0)) or (override is None and (type(epochs) is not int or epochs < 0)):
            raise ValueError('FAC pretraining steps/epochs must be nonnegative integers')
        self.bc_steps = override if override is not None else epochs * ((size + self.bc_batch_size - 1) // self.bc_batch_size)
        if config.get('data_options', {}).get('goal_sampling'):
            raise ValueError('FAC density caching requires fixed conditioning observations; resampled goals are not a source FAC protocol')
        self.source = dataset
        while hasattr(self.source, 'source'):
            self.source = self.source.source
        if getattr(self.source, 'sampling_schedule', None) == 'source_cyclic':
            raise ValueError('FAC requires a fixed global row sampler for its full density cache; source_cyclic shard replacement is unsupported')
        self.path = self.output / 'estimated_logp.npy'
        self.identity = dict(version=1, rows=size, horizon=self.horizon,
            primitive_discount=self.discount, dataset_identity=getattr(dataset, 'digest', getattr(dataset, 'identity', None)),
            bc_steps=self.bc_steps, bc_batch_size=self.bc_batch_size, density_batch_size=self.density_batch_size,
            logp_method=cfg['logp_method'], density_cache_seed=cfg.get('density_cache_seed'))
        self.phase, self.cursor, self.rng = 'behavior_pretraining', 0, None
        self.minimum, self.cache_sha256, self.behavior_sha256 = None, None, None
        self.cache = None
        if state is not None:
            if state['identity'] != self.identity:
                raise ValueError('FAC preparation protocol or dataset changed across resume')
            for name in ('phase', 'cursor', 'rng', 'minimum', 'cache_sha256', 'behavior_sha256'):
                setattr(self, name, state[name])
            if self.phase != 'behavior_pretraining':
                self._open_cache()
                if self._behavior_hash(agent) != self.behavior_sha256:
                    raise ValueError('FAC density cache does not belong to the restored frozen behavior model')
                if self.phase == 'ready':
                    from doublemdp.data import file_sha256
                    if file_sha256(self.path) != self.cache_sha256:
                        raise ValueError('FAC density cache checksum changed')
        self._manifest(agent)

    @staticmethod
    def _behavior_hash(agent):
        import flax.serialization
        from collections.abc import Mapping
        from doublemdp.data import arrays_sha256
        leaves = {}
        def collect(tree, path=''):
            if isinstance(tree, Mapping):
                for key, child in tree.items():
                    collect(child, path+'/'+str(key))
            else:
                leaves[path] = np.asarray(tree)
        collect(flax.serialization.to_state_dict(_base(agent).native.bc_network.params))
        return arrays_sha256(leaves)

    @property
    def ready(self):
        return self.phase == 'ready'

    def state_dict(self):
        return dict(identity=self.identity, phase=self.phase, cursor=self.cursor,
                    rng=None if self.rng is None else np.asarray(self.rng), minimum=self.minimum,
                    cache_sha256=self.cache_sha256, behavior_sha256=self.behavior_sha256)

    def _manifest(self, agent):
        write_json(self.output / 'preparation.json', dict(self.identity,
            phase=self.phase, behavior_updates=int(_base(agent).pretraining_updates),
            cached_rows=self.cursor, minimum_log_density=self.minimum,
            cache_sha256=self.cache_sha256, behavior_sha256=self.behavior_sha256,
            budget='BC preparation precedes the separately counted AC --steps budget',
            density_rng='private sequential split of frozen BC agent RNG unless explicitly overridden',
            augmentation='source paired augmentation during native BC/AC; disabled for density pass'))

    def _open_cache(self):
        if not self.path.is_file():
            raise FileNotFoundError(f'FAC checkpoint needs its density cache: {self.path}')
        self.cache = np.load(self.path, mmap_mode='r+')
        if self.cache.shape != (len(self.dataset),) or self.cache.dtype != np.float32:
            raise ValueError('FAC density cache shape/dtype differs from the offline source')

    def _candidates(self, indices):
        if self.horizon > 1:
            from doublemdp.agents.common.chunk import macro_candidates
            if hasattr(self.source, 'offsets') and getattr(self.dataset, 'dataset_indices', None) is None:
                # The public shard source exposes global row indices but keeps
                # only one shard's episode boundaries resident at a time.
                from types import SimpleNamespace
                indices = np.asarray(indices, np.int64)
                shard_ids = np.searchsorted(self.source.offsets[1:], indices, side='right')
                parts, eligibility, positions = [], [], []
                for shard in np.unique(shard_ids):
                    selected = np.flatnonzero(shard_ids == shard)
                    offset = int(self.source.offsets[shard])
                    child = self.source._open(int(shard))
                    view = SimpleNamespace(episode_ends=child.episode_ends,
                        read=lambda rows, offset=offset: self.dataset.read(rows + offset))
                    batch, valid = macro_candidates(view, indices[selected]-offset, self.horizon, self.discount)
                    parts.append(batch); eligibility.append(valid); positions.extend(selected)
                order = np.argsort(positions)
                return tree_map(lambda x: x[order], _join(parts)), np.concatenate(eligibility)[order]
            return macro_candidates(self.dataset, indices, self.horizon, self.discount)
        batch = self.dataset.read(indices)
        eligible = np.ones(len(indices), bool)
        if self.common:
            eligible = (batch['masks'] == 0) | (batch['next_action_valid'] != 0)
        return batch, eligible

    def sample_batch(self, size=None, *, density=True):
        if density and not self.ready:
            raise RuntimeError('FAC actor-critic updates require a completed frozen behavior density cache')
        size = int(self.run_config['batch_size'] if size is None else size)
        parts, remaining = [], size
        for _ in range(100):
            count = max(remaining, 8) if self.common or self.horizon > 1 else remaining
            indices = self.dataset.rng.randint(len(self.dataset), size=count)
            batch, eligible = self._candidates(indices)
            selected = np.flatnonzero(eligible)[:remaining]
            if not len(selected):
                continue
            batch = tree_map(lambda x: x[selected], batch)
            if density:
                batch['estimated_logp'] = np.asarray(self.cache[indices[selected]])
                batch['estimated_logp_min'] = np.full(len(selected), self.minimum, np.float32)
                if not np.isfinite(batch['estimated_logp']).all():
                    raise ValueError('FAC sampled a row without a frozen behavior density')
            parts.append(batch)
            remaining -= len(selected)
            if remaining == 0:
                break
        if remaining:
            raise ValueError('FAC found insufficient eligible offline action chunks')
        batch = _join(parts)
        if hasattr(self.dataset, 'transform_batch'):
            batch = self.dataset.transform_batch(batch)
        return batch

    def advance(self, agent):
        """Execute one BC optimizer step or one deterministic cache block."""
        import jax
        base = _base(agent)
        if self.phase == 'behavior_pretraining' and int(base.pretraining_updates) < self.bc_steps:
            batch = self.sample_batch(self.bc_batch_size, density=False)
            base, metrics = base.pretrain(batch)
            if getattr(agent, 'chunk_port', False):
                agent.base = base
            else:
                agent = base
            metrics = dict(metrics, fac_behavior_updates=int(base.pretraining_updates), fac_behavior_budget=self.bc_steps)
            if int(base.pretraining_updates) == 1 or int(base.pretraining_updates) % self.run_config.get('log_interval', 1000) == 0:
                self._manifest(agent)
            return agent, metrics, batch
        if self.phase == 'behavior_pretraining':
            self.phase = 'density_cache'
            self.behavior_sha256 = self._behavior_hash(agent)
            seed = base.config.get('density_cache_seed')
            self.rng = base.native.rng if seed is None else jax.random.PRNGKey(int(seed))
            self.cache = np.lib.format.open_memmap(self.path, mode='w+', dtype=np.float32, shape=(len(self.dataset),))
            self.cache[:] = np.nan
            self.cache.flush()
        if self.phase == 'ready':
            return agent, {}, None
        end = min(self.cursor + self.density_batch_size, len(self.dataset))
        indices = np.arange(self.cursor, end, dtype=np.int64)
        batch, eligible = self._candidates(indices)
        # Native H1 caches every data row, even when a controlled AC sampler
        # later excludes rows lacking recorded next actions. H>1 has no defined
        # nonterminal macro action outside the declared chunk eligibility.
        if self.horizon == 1:
            eligible[:] = True
        selected = np.flatnonzero(eligible)
        self.rng, key = jax.random.split(self.rng)
        if len(selected):
            query = tree_map(lambda x: x[selected], batch)
            values = np.asarray(base.estimate_logp(query['observations'], query['actions'], key), dtype=np.float32)
            if values.shape != (len(selected),) or not np.isfinite(values).all():
                raise FloatingPointError('FAC behavior density must be a finite scalar for every cached training row')
            self.cache[indices[selected]] = values
            block_minimum = float(values.min())
            self.minimum = block_minimum if self.minimum is None else min(self.minimum, block_minimum)
        self.cache.flush()
        self.cursor = end
        if self.cursor == len(self.dataset):
            if self.minimum is None:
                raise ValueError('FAC density cache has no eligible rows')
            from doublemdp.data import file_sha256
            self.cache_sha256 = file_sha256(self.path)
            self.phase = 'ready'
        self._manifest(agent)
        return agent, dict(fac_cached_rows=self.cursor, fac_cache_total_rows=len(self.dataset)), None
