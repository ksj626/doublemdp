"""Explicit common SMDP action-chunk port of the existing H1 baseline kernels.

An action is a jointly predicted flattened H*A vector, never action repetition.
Targets use sum(gamma**i * r_i) and gamma**H at a full-chunk successor.
True terminals retain their reward and zero-pad unused actions; bootstrapped
rows require a recorded successor chunk, shared by every method for ReBRAC.
This is a new controlled variant, not a native-source reproduction.
"""
import numpy as np
from doublemdp.sampling import tree_map, rql_transition_batch
from doublemdp.registry import RQL_METHODS


def macro_candidates(source, starts, horizon, discount):
    """Build terminal-aware macro rows at specified starts and their eligibility.

    Shared by uniform chunk sampling and FAC's deterministic density-cache pass.
    Source indices stay in the caller's namespace; no RNG is consumed here.
    """
    starts = np.asarray(starts, dtype=np.int64)
    active = getattr(source, 'active_source', source)
    ends = np.asarray(active.episode_ends)
    if ends.ndim != 1 or not len(ends):
        raise ValueError('Chunk port requires recorded episode boundaries')
    end = ends[np.searchsorted(ends, starts)]
    indices = starts[:, None] + np.arange(2 * horizon)
    in_episode = indices <= end[:, None]
    rows = active.read(np.minimum(indices, end[:, None]).reshape(-1))
    rows = tree_map(lambda x: x.reshape(len(starts), 2 * horizon, *x.shape[1:]), rows)
    masks = np.asarray(rows['masks'])
    # Include the terminal transition itself, then stop (no repeated rewards).
    alive = np.cumprod(np.c_[np.ones(len(starts)), masks[:, :-1]], axis=1) * in_episode
    current = alive[:, :horizon].astype(bool)
    lengths = current.sum(axis=1)
    last = lengths - 1
    at = np.arange(len(starts))
    bootstrap = masks[at, last].astype(np.float32)
    following_valid = alive[:, horizon:].astype(bool)
    following_terminal = np.any((masks[:, horizon:] == 0) & following_valid, axis=1)
    has_following = following_valid.all(axis=1) | following_terminal
    eligible = (bootstrap == 0) | ((lengths == horizon) & has_following)
    actions = rows['actions']
    action_mask = current[..., None]
    next_mask = following_valid[..., None]
    rewards = np.sum(rows['rewards'][:, :horizon] * current * discount ** np.arange(horizon), axis=1)
    batch = dict(
        observations=tree_map(lambda x: x[:, 0], rows['observations']),
        actions=np.where(action_mask, actions[:, :horizon], 0).reshape(len(starts), -1),
        next_actions=np.where(next_mask, actions[:, horizon:], 0).reshape(len(starts), -1),
        next_observations=tree_map(lambda x: x[at, last], rows['next_observations']),
        rewards=rewards.astype(np.float32), masks=bootstrap,
        terminals=np.maximum(rows['terminals'][at, last], 1-bootstrap).astype(np.float32),
        next_action_valid=has_following.astype(np.float32),
        _chunk_steps=lengths.astype(np.int32))
    return batch, eligible


def macro_batch(source, size, horizon, discount):
    active = getattr(source, 'active_source', source)
    parts = []
    remaining = size
    for _ in range(100):
        starts = active.rng.randint(len(active), size=max(remaining, 8))
        batch, eligible = macro_candidates(source, starts, horizon, discount)
        chosen = np.flatnonzero(eligible)[:remaining]
        if not len(chosen):
            continue
        parts.append(tree_map(lambda x: x[chosen], batch))
        remaining -= len(chosen)
        if not remaining:
            break
    if remaining:
        raise ValueError('Insufficient eligible chunks: need terminal chunks or recorded bootstrapped successor chunks')
    def join(values):
        if isinstance(values[0], dict):
            return {key: join([v[key] for v in values]) for key in values[0]}
        return np.concatenate(values)
    return join(parts)


class ChunkAgent:
    chunk_port = True

    def __init__(self, base, method, horizon, action_dim, discount, source_variant=None):
        self.base, self.method = base, method
        self.horizon, self.action_dim = int(horizon), int(action_dim)
        self.primitive_discount, self.source_variant = float(discount), source_variant

    def __getattr__(self, key):
        return getattr(self.base, key)

    @property
    def native(self):
        # Training accounting expects the BDPO phase counters on this object.
        return self.base

    def update(self, batch):
        self.base, metrics = self.base.update(batch)
        return self, metrics

    def sample_batch(self, source, size):
        from doublemdp.registry import method_spec
        def sample(count):
            batch = macro_batch(source, count, self.horizon, self.primitive_discount)
            if self.method in RQL_METHODS:
                adapted = rql_transition_batch(batch)
                adapted['_chunk_steps'] = batch['_chunk_steps']
                return adapted
            spec = method_spec(self.method)
            kind = spec.get('variants', {}).get(self.source_variant, {}).get('batch_kind', spec['batch_kind'])
            if kind == 'qam_sequence':
                for key in ('actions', 'next_observations', 'rewards', 'masks', 'terminals'):
                    batch[key] = tree_map(lambda x: x[:, None], batch[key])
                batch['valid'] = np.ones((count, 1), np.float32)
            return batch
        required = self.base.batch_requirements() if hasattr(self.base, 'batch_requirements') else None
        return {key: sample(count) if count else None for key, count in required.items()} if required else sample(size)

    def sample_actions(self, observations, seed=0, **kwargs):
        from doublemdp.evaluate import policy_actions
        actions = policy_actions(self.base, observations, self.method, seed,
                                 single_candidate=kwargs.get('num_samples') == 1)
        return actions.reshape(len(actions), self.horizon, self.action_dim)

    def inference_cost(self, **kwargs):
        from doublemdp.evaluate import inference_cost
        return dict(inference_cost(self.base, self.method), action_chunk_length=self.horizon,
                    chunk_variant='common_flat_smdp_v1')

    def snapshot(self):
        from doublemdp.train import serialize_agent
        return dict(chunk_port='common_flat_smdp_v1', method=self.method,
                    horizon=self.horizon, action_dim=self.action_dim,
                    primitive_discount=self.primitive_discount, source_variant=self.source_variant,
                    base=serialize_agent(self.base, self.method))

    @classmethod
    def restore(cls, state, dataset):
        from doublemdp.train import restore_agent, example
        from doublemdp.registry import agent_class
        method = state['method']
        if method in RQL_METHODS:
            batch = example(dataset)
            actions = np.zeros((1, state['horizon'] * state['action_dim']), np.float32)
            base = agent_class(method).create(0, batch['observations'], actions, state['base']['config'])
            base = base.restore_state_dict(state['base']['state'])
        else:
            base = restore_agent(state['base'], method, dataset)
        return cls(base, method, state['horizon'], state['action_dim'],
                   state['primitive_discount'], state.get('source_variant'))
