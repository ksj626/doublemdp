import numpy as np
import pytest

from doublemdp.agents.common.chunk import macro_batch
from doublemdp.data import OfflineDataset


def source():
    n = 40
    masks = np.ones(n, np.float32)
    masks[9] = masks[39] = 0
    terminal = np.zeros(n, np.float32)
    terminal[[9, 29, 39]] = 1
    return OfflineDataset(dict(observations=np.arange(n, dtype=np.float32)[:, None],
        next_observations=np.arange(1, n+1, dtype=np.float32)[:, None],
        actions=(np.arange(n, dtype=np.float32)+1)[:, None],
        rewards=np.arange(1, n+1, dtype=np.float32), masks=masks, terminals=terminal), seed=17)


def test_chunk_targets_terminal_padding_successor_and_no_episode_crossing():
    data = source()
    batch = macro_batch(data, 2048, 5, .9)
    starts = batch['observations'][:, 0].astype(int)
    assert {0, 9, 10, 20, 30, 39} <= set(starts)
    assert not set(range(21, 30)) & set(starts)  # timeout lacks recorded successor chunk
    for row, start in enumerate(starts):
        end = 9 if start < 10 else 29 if start < 30 else 39
        length = min(5, end-start+1)
        expected = np.arange(start+1, start+length+1)
        assert batch['rewards'][row] == pytest.approx(np.dot(.9**np.arange(length), expected))
        np.testing.assert_array_equal(batch['actions'][row, :length], expected)
        np.testing.assert_array_equal(batch['actions'][row, length:], 0)
        assert batch['next_observations'][row, 0] == start+length
        assert batch['_chunk_steps'][row] == length
        if batch['masks'][row]:
            assert length == 5 and batch['next_action_valid'][row]
            n = min(5, end-start-4)
            np.testing.assert_array_equal(batch['next_actions'][row, :n], np.arange(start+6, start+6+n))
        else:
            assert start+length-1 in (9, 39)


def test_early_terminal_mask_stops_rewards_even_before_recorded_boundary():
    data = source()
    arrays = {k: v.copy() for k, v in data.arrays.items()}
    arrays['masks'][2] = 0
    data = OfflineDataset(arrays, seed=0)
    batch = macro_batch(data, 1000, 5, .5)
    index = np.flatnonzero(batch['observations'][:, 0] == 0)[0]
    assert batch['rewards'][index] == pytest.approx(1 + .5*2 + .25*3)
    assert batch['masks'][index] == 0
    np.testing.assert_array_equal(batch['actions'][index], [1, 2, 3, 0, 0])


def test_sampler_rng_resume_is_exact():
    data = source()
    macro_batch(data, 7, 5, .99)
    state = data.state_dict()
    expected = macro_batch(data, 7, 5, .99)
    restored = source()
    restored.load_state_dict(state)
    actual = macro_batch(restored, 7, 5, .99)
    for key in expected:
        np.testing.assert_array_equal(actual[key], expected[key])


@pytest.mark.parametrize('method', ['bc', 'rql', 'adjointer', 'fbrac'])
def test_chunk_checkpoint_restores_actions_and_next_optimizer_update(method):
    import jax
    from doublemdp.train import create_agent, serialize_agent, restore_agent, sample_batch
    from doublemdp.evaluate import policy_actions
    data = source()
    agent_config = (dict(hidden_dims=[16, 16], max_steps=20) if method == 'bc' else
                    dict(h=1, discount=.99**5, flow_steps=2, ensemble_ct=2,
                         actor_hidden_dims=[16, 16], value_hidden_dims=[16, 16]))
    if method == 'fbrac':
        agent_config = dict(discount=.99**5, flow_steps=2, num_qs=2,
                            actor_hidden_dims=[16, 16], value_hidden_dims=[16, 16])
    config = dict(method=method, seed=7, batch_size=8, agent=agent_config,
                  action_chunk_port=dict(horizon=5, primitive_discount=.99))
    original = create_agent(config, data)
    original, _ = original.update(sample_batch(data, config, original))
    saved = serialize_agent(original, method)
    restored = restore_agent(saved, method, data)
    obs = np.array([[0.], [1.]], np.float32)
    actions = policy_actions(original, obs, method, seed=22)
    assert actions.shape == (2, 5, 1)
    np.testing.assert_array_equal(actions, policy_actions(restored, obs, method, seed=22))
    batch = sample_batch(data, config, original)
    original, _ = original.update(batch)
    restored, _ = restored.update(batch)
    expected = jax.tree_util.tree_leaves(serialize_agent(original, method))
    actual = jax.tree_util.tree_leaves(serialize_agent(restored, method))
    for a, b in zip(actual, expected): np.testing.assert_array_equal(a, b)


def test_chunk_sampler_rejects_timeout_only_insufficient_sequences():
    data = source()
    arrays = {k: v[:3].copy() for k, v in data.arrays.items()}
    arrays['terminals'][-1] = 1
    with pytest.raises(ValueError, match='Insufficient eligible chunks'):
        macro_batch(OfflineDataset(arrays), 8, 5, .99)
