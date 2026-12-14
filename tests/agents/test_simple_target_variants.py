"""Target switches must survive real updates and checkpoint continuation."""
import jax
import numpy as np
import pytest

from doublemdp.registry import agent_class
from tests.helpers.native_sources import batch, tree_close


@pytest.mark.parametrize('method', ['iql', 'rebrac', 'idql'])
@pytest.mark.parametrize('mode', ['online', 'self_regularized', 'functional_regularized', 'crossq'])
def test_target_updates_normalization_and_checkpoint_continuation(method, mode):
    data = batch()
    cfg = dict(target_learning=dict(mode=mode, self_regularized_steps=3,
                                    normalization_warmup=0, reference_period=2))
    cfg.update({'iql': dict(hidden_dims=[8], max_steps=30),
                'rebrac': dict(hidden_dim=8, actor_n_hiddens=1, critic_n_hiddens=1),
                'idql': dict(critic_hidden_dims=[8], actor_num_blocks=1, T=2, N=2)}[method])
    cls = agent_class(method)
    agent = cls.create(11, data['observations'], data['actions'], cfg)
    native = getattr(agent, 'native', agent)
    initial = jax.tree_util.tree_map(lambda x: np.asarray(x).copy(), native.critic.params)
    agent, metrics = agent.update(data)
    assert all(np.isfinite(x) for x in metrics.values())
    assert metrics['critic_inner_steps'] >= 1
    native = getattr(agent, 'native', agent)
    if mode == 'self_regularized':
        assert metrics['critic_inner_steps'] > 1
        assert metrics['target_regularizer'] > 0
    if mode == 'functional_regularized':
        tree_close(native.critic.reference_params, initial)
    else:
        assert native.critic.reference_params is None
    if mode == 'crossq':
        leaves = jax.tree_util.tree_leaves(native.critic.batch_stats)
        assert any(np.any(np.asarray(x) != 0) for x in leaves)
    restored = cls.from_state_dict(agent.state_dict())
    tree_close(agent.state_dict(), restored.state_dict())
    np.testing.assert_allclose(agent.sample_actions(data['observations'], seed=14),
                               restored.sample_actions(data['observations'], seed=14))
    _, metrics = agent.update(data)
    restored.update(data)
    tree_close(agent.state_dict(), restored.state_dict())
    if mode == 'functional_regularized':
        assert metrics['target_regularizer'] > 0
        native = getattr(agent, 'native', agent)
        tree_close(native.critic.reference_params, native.critic.params)
