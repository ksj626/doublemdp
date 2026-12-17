"""Fixed offline Bellman probes, independent of training targets and RNG streams.

The reported quantity is the sampled squared Bellman residual, not an unbiased
estimate of the square of a conditional expectation. Both Q evaluations use the
current online ensemble mean, including for IQL-style value-learning agents.
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np

from doublemdp.logging import load_checkpoint, save_checkpoint, write_json
from doublemdp.registry import RQL_METHODS
from doublemdp.sampling import tree_map

# Direct_DMD learns only V(s) and a teacher-to-student log ratio, no Q(s,a).
NO_ACTION_VALUE = ('bc', 'direct_dmd')


def action_protocol(agent, method):
    if getattr(agent, 'chunk_port', False):
        return int(agent.horizon), float(agent.primitive_discount)
    cfg = getattr(agent, 'config', getattr(agent, 'config_dict', {}))
    horizon = int(cfg.get('h', 1)) if method in RQL_METHODS else int(
        cfg.get('horizon_length', 1) if cfg.get('action_chunking', False) else 1)
    discount = cfg.get('discount', cfg.get('gamma', cfg.get('critic', {}).get('discount', .99)))
    return horizon, float(discount)


class NoEligibleChunks(ValueError):
    """The source could not supply enough diagnostic action chunks."""


def fixed_batch(dataset, size, horizon, discount, seed, *, full_chunks=False):
    """Uniform valid starts, terminal-aware chunks; restore all source state."""
    saved = copy.deepcopy(dataset.state_dict())
    numpy_state = np.random.get_state()
    active = getattr(dataset, 'active_source', dataset)
    rng = np.random.RandomState(seed)
    try:
        # Goal-conditioned readers may sample goals. Their RNG is also restored.
        np.random.seed(seed)
        if hasattr(active, 'rng'):
            active.rng.seed(seed)
        if full_chunks:
            # A prepared source may delegate goal sampling to its underlying reader.
            reader = getattr(active, 'source', None)
            if hasattr(reader, 'rng'):
                reader.rng.seed(seed)
        ends = getattr(active, 'episode_ends', None)
        if horizon > 1 and ends is None:
            raise ValueError('Chunk Bellman diagnostics require recorded episode boundaries')
        ends = None if ends is None else np.asarray(ends)
        parts = []
        remaining = size
        for _ in range(100):
            starts = rng.randint(len(active), size=max(remaining, 8))
            end = starts if horizon == 1 else ends[np.searchsorted(ends, starts)]
            indices = np.minimum(starts[:, None] + np.arange(horizon), end[:, None])
            rows = active.read(indices.reshape(-1))
            rows = tree_map(lambda x: np.asarray(x).reshape(len(starts), horizon, *np.shape(x)[1:]), rows)
            masks = np.asarray(rows['masks'])
            in_episode = starts[:, None] + np.arange(horizon) <= end[:, None]
            alive = np.cumprod(np.c_[np.ones(len(starts)), masks[:, :-1]], axis=1) * in_episode
            lengths = alive.sum(1).astype(int)
            at, last = np.arange(len(starts)), lengths - 1
            bootstrap = masks[at, last]
            eligible = lengths == horizon
            if not full_chunks:
                eligible |= bootstrap == 0
            chosen = np.flatnonzero(eligible)[:remaining]
            if not len(chosen):
                continue
            batch = dict(
                observations=tree_map(lambda x: x[:, 0], rows['observations']),
                next_observations=tree_map(lambda x: x[at, last], rows['next_observations']),
                actions=np.where(alive[..., None], rows['actions'], 0).reshape(len(starts), -1),
                rewards=np.sum(rows['rewards'] * alive * discount ** np.arange(horizon), axis=1),
                discounts=discount ** lengths * bootstrap,
                source_indices=indices,
                valid_steps=lengths,
            )
            parts.append(tree_map(lambda x: x[chosen], batch))
            remaining -= len(chosen)
            if not remaining:
                break
        if remaining:
            raise NoEligibleChunks('Insufficient eligible action chunks in the fixed diagnostic sample')
        def join(values):
            if isinstance(values[0], dict):
                return {key: join([value[key] for value in values]) for key in values[0]}
            return np.concatenate(values)
        return join(parts)
    finally:
        dataset.load_state_dict(saved)
        np.random.set_state(numpy_state)


def current_q(agent, method, observations, actions):
    """Read the environment-action endpoint Q, reducing online heads by mean."""
    if getattr(agent, 'chunk_port', False):
        agent = agent.base
    actions = np.asarray(actions).reshape(len(actions), -1)
    if method == 'diffusion_ql':
        import torch
        from doublemdp.agents.simple._observations import pack_observations
        model = agent.native.critic
        training = model.training
        try:
            model.eval()
            with torch.no_grad():
                obs = torch.as_tensor(pack_observations(observations), device=agent.config['device'], dtype=torch.float32)
                act = torch.as_tensor(actions, device=agent.config['device'], dtype=torch.float32)
                values = torch.stack(model(obs, act)).mean(0).detach().cpu().numpy()
        finally:
            model.train(training)
        return values.reshape(-1)

    import jax.numpy as jnp
    if hasattr(agent, 'prepare_observations'):
        observations = agent.prepare_observations(observations)
    elif isinstance(observations, dict):
        from doublemdp.agents.simple._observations import pack_observations
        observations = pack_observations(observations)
    obs, act = jnp.asarray(observations), jnp.asarray(actions)
    if method in RQL_METHODS:
        # At flow time 1 the expanded value is the environment-action Q.
        values = agent.network.select('value')(jnp.concatenate([obs, act, jnp.ones((len(act), 1))], -1))
    elif method in ('e_dmd', 'direct_qflow_dmd'):
        # E_DMD's energy at t=0 is the clean action value for deterministic targets;
        # direct_qflow_dmd's value at flow time 1 is its Q.
        values = agent.native.action_value(obs, act)
    elif hasattr(agent, 'network'):
        values = agent.network.select('critic')(obs, act)
    elif method == 'bdpo':
        values = agent.q0(obs, act)
    elif method == 'rebrac':
        model = agent.critic
        values = model.predict(obs, act) if hasattr(model, 'predict') else model.apply_fn(model.params, obs, act)
    elif method == 'iql':
        values = agent.native.critic(obs, act)
    elif method == 'dac':
        values = agent.native.critic(obs, act)
    elif method == 'idql':
        model = agent.native.critic
        values = model.predict(obs, act) if hasattr(model, 'predict') else model.apply_fn({'params': model.params}, obs, act)
    else:
        raise ValueError(f'No online action-value probe for {method}')
    values = np.asarray(values)
    if values.ndim == 1:
        return values
    if values.shape[-1] == 1 and values.ndim > 2:
        values = values[..., 0]
    return values.mean(0).reshape(-1)


class BellmanProbe:
    """One saved diagnostic batch and fixed next-action seed for a run."""

    def __init__(self, output, dataset, agent, config):
        self.method = config['method']
        self.path = Path(output) / 'diagnostics' / 'bellman_batch.pkl'
        options = config.get('diagnostics', {})
        horizon, discount = action_protocol(agent, self.method)
        self.metadata = dict(
            version=1, batch_size=int(options.get('batch_size', 256)),
            seed=int(options.get('seed', 1729)), horizon=horizon, primitive_discount=discount,
            dataset_identity=getattr(dataset, 'digest', getattr(dataset, 'identity', None)),
            quantity='mean((mean_heads Q_online(s,a) - R_h - gamma^h mask mean_heads Q_online(s_next,a_next))^2)',
            next_action_policy='deployment policy with fixed independent seed',
            q_endpoint='environment action; RQL/Adjointer flow time 1; BDPO q0',
            interpretation='sampled residual, not squared conditional expectation or true value error',
        )
        if self.metadata['batch_size'] < 1:
            raise ValueError('diagnostics.batch_size must be positive')
        if self.path.exists():
            saved = load_checkpoint(self.path)
            if saved['metadata'] != self.metadata:
                raise ValueError('Saved fixed Bellman batch differs from the requested diagnostic protocol')
            self.batch = saved['batch']
        else:
            self.batch = fixed_batch(dataset, self.metadata['batch_size'], horizon, discount, self.metadata['seed'])
            save_checkpoint(self.path, dict(metadata=self.metadata, batch=self.batch))
        from doublemdp.data import file_sha256
        write_json(self.path.with_suffix('.json'), dict(self.metadata, batch_sha256=file_sha256(self.path)))

    def measure(self, agent):
        from doublemdp.evaluate import policy_actions
        batch = self.batch
        next_actions = policy_actions(agent, batch['next_observations'], self.method, self.metadata['seed'])
        q = current_q(agent, self.method, batch['observations'], batch['actions'])
        q_next = current_q(agent, self.method, batch['next_observations'], next_actions)
        base = agent.base if getattr(agent, 'chunk_port', False) else agent
        # Q-Flow's source kernel alone scales rewards inside its TD objective.
        scale = float(getattr(base, 'config', {}).get('reward_scale', 1.))
        target = scale * batch['rewards'] + batch['discounts'] * q_next
        return {'diagnostics/squared_bellman_error': float(np.mean(np.square(q - target))),
                'diagnostics/q_mean': float(q.mean())}
