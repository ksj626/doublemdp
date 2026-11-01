"""Declared native samplers and the shared controlled transition distribution."""
import numpy as np


def tree_map(function, value):
    return {key: tree_map(function, item) for key, item in value.items()} if isinstance(value, dict) else function(value)


def tree_stack(values, axis=0):
    if isinstance(values[0], dict):
        return {key: tree_stack([value[key] for value in values], axis) for key in values[0]}
    return np.stack(values, axis)


def transition_batch(source, batch_size, *, common=False):
    if not common: return source.sample(batch_size)
    # ReBRAC requires a recorded successor action for bootstrapped rows. Apply
    # this eligibility rule to EVERY method in the controlled track. Genuine
    # terminal rewards remain eligible even without a successor action.
    batches = []; remaining = batch_size
    for _ in range(100):
        indices = source.rng.randint(len(source), size=max(remaining, 8))
        batch = source.read(indices)
        eligible = (np.asarray(batch['masks']).reshape(-1) == 0) | (np.asarray(batch['next_action_valid']).reshape(-1) != 0)
        count = min(int(eligible.sum()), remaining)
        if count:
            chosen = np.flatnonzero(eligible)[:count]
            batches.append(tree_map(lambda value: value[chosen], batch)); remaining -= count
        if not remaining: break
    if remaining: raise ValueError('No sufficient recorded-successor transitions for the common sampling track')
    def concatenate(items):
        if isinstance(items[0], dict): return {key: concatenate([item[key] for item in items]) for key in items[0]}
        return np.concatenate(items, axis=0)
    return concatenate(batches)


def rql_transition_batch(batch):
    """Audited h=1 successor adapter, retaining exactly one terminal reward."""
    count = len(batch['actions'])
    return dict(observations=tree_stack([batch['observations'], batch['next_observations']]),
                actions=np.stack([batch['actions'], batch['actions']]),
                rewards=np.stack([batch['rewards'], np.zeros(count, np.float32)]),
                masks=np.stack([batch['masks'], batch['masks']]),
                terminals=np.stack([batch['terminals'], batch['terminals']]))


def rql_native_batch(source, batch_size, horizon):
    if hasattr(source, 'sample_rql'): return source.sample_rql(batch_size, horizon)
    active = getattr(source, 'active_source', source)
    starts, ends = np.asarray(active.episode_starts), np.asarray(active.episode_ends)
    eligible = np.flatnonzero(ends > starts)
    if not len(eligible):
        if horizon != 1: raise ValueError('Terminal-bandit source requires h=1')
        return rql_transition_batch(active.sample(batch_size))
    selected = active.rng.choice(eligible, batch_size, replace=batch_size >= len(starts) or batch_size > len(eligible))
    first = active.rng.randint(starts[selected], ends[selected])
    indices = np.minimum(np.arange(horizon+1)[:, None]+first, ends[selected])
    batch = active.read(indices.reshape(-1))
    shape = indices.shape
    return {key: tree_map(lambda value: value.reshape(*shape, *value.shape[1:]), batch[key])
            for key in ('observations', 'actions', 'rewards', 'masks', 'terminals')}


def chunk_batch(source, batch_size, horizon, discount, *, common=False):
    """QAM source's discounted prefixes, masks and separate valid suffixes.

    Native starts are exactly uniform 0..N-H inclusive. The common h=1 track
    starts from the same eligible transition distribution as every other method.
    """
    if common:
        if horizon != 1: raise ValueError('Common controlled chunks currently require horizon=1')
        first = transition_batch(source, batch_size, common=True)
        return dict(observations=first['observations'], actions=first['actions'][:, None],
                    next_observations=tree_map(lambda x: x[:, None], first['next_observations']),
                    rewards=first['rewards'][:, None], masks=first['masks'][:, None],
                    terminals=first['terminals'][:, None], valid=np.ones((batch_size, 1), np.float32))
    active = getattr(source, 'active_source', source)
    if len(active) < horizon: raise ValueError('Dataset is shorter than the native action chunk')
    indices = active.rng.randint(len(active)-horizon+1, size=batch_size)
    rows = [active.read(indices+i) for i in range(horizon)]
    rewards = np.zeros((batch_size, horizon), dtype=float)
    masks = np.ones_like(rewards); terminals = np.zeros_like(rewards); valid = np.ones_like(rewards)
    successors = []
    for step, row in enumerate(rows):
        if step == 0:
            rewards[:, 0], masks[:, 0], terminals[:, 0] = row['rewards'], row['masks'], row['terminals']
        else:
            valid[:, step] = 1-terminals[:, step-1]
            rewards[:, step] = rewards[:, step-1]+row['rewards']*discount**step*valid[:, step]
            masks[:, step] = np.minimum(masks[:, step-1], row['masks'])*valid[:, step]+masks[:, step-1]*(1-valid[:, step])
            terminals[:, step] = np.maximum(terminals[:, step-1], row['terminals'])
        if step == 0: successors.append(row['next_observations'])
        else:
            def select(current, previous):
                if isinstance(current, dict): return {key: select(current[key], previous[key]) for key in current}
                weight = valid[:, step].reshape((batch_size,)+(1,)*(current.ndim-1))
                # Preserve uint8 camera tensors; arithmetic masking promotes
                # them to floats and breaks the explicit raw-image contract.
                return np.where(weight != 0, current, previous)
            successors.append(select(row['next_observations'], successors[-1]))
    return dict(observations=rows[0]['observations'], actions=np.stack([row['actions'] for row in rows], 1),
                next_observations=tree_stack(successors, axis=1), rewards=rewards, masks=masks, terminals=terminals, valid=valid)
