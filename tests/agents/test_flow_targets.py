"""All flow value variants train, retain their policies, and resume exactly."""
import jax
import numpy as np
import pytest

from doublemdp.registry import agent_class
from tests.agents.test_flow_parity import config_for, batch_for, tree_close


@pytest.mark.parametrize('method', ['fql', 'fbrac', 'qam', 'qsm_offline_port', 'ifql', 'qflow', 'rql', 'adjointer'])
@pytest.mark.parametrize('mode', ['online', 'self_regularized', 'functional_regularized', 'crossq'])
def test_flow_target_update_and_complete_resume(method, mode):
    target = dict(mode=mode, self_regularized_steps=2, reference_period=2, normalization_warmup=0)
    cls = agent_class(method)
    if method in ('rql', 'adjointer'):
        from tests.agents.test_rql import small_config, batch_for as rql_batch
        cfg = small_config(1)
        cfg.update(actor_hidden_dims=(8,), value_hidden_dims=(8,), flow_steps=2, target_learning=target)
        data = rql_batch(cfg)
        agent = cls.create(21, data['observations'][0], data['actions'][0], cfg)
        def restore(a):
            return cls.create(21, data['observations'][0], data['actions'][0], cfg).restore_state_dict(a.state_dict())
        obs = data['observations'][0, 0]
    else:
        cfg = config_for(method)
        cfg.update(actor_hidden_dims=(8,), value_hidden_dims=(8,), flow_steps=2, diffusion_steps=2, target_learning=target)
        data = batch_for()
        agent = cls.create(21, data['observations'], data['actions'], cfg)
        restore = cls.from_state_dict
        obs = data['observations'][0]
    assert not any(k.startswith('modules_target_') and ('critic' in k or 'value' in k) for k in agent.network.params)
    initial = agent.network.reference_params
    agent, metrics = agent.update(data)
    assert all(np.isfinite(np.asarray(v)).all() for v in metrics.values())
    if mode == 'self_regularized':
        assert int(metrics['target_learning/critic_steps']) == 2
        assert float(metrics['critic/regularization']) > 0
    if mode == 'functional_regularized':
        tree_close(initial, agent.network.reference_params, 0, 0)
    if mode == 'crossq':
        assert agent.network.batch_stats
    restored = restore(agent.state_dict()) if method not in ('rql', 'adjointer') else restore(agent)
    key = jax.random.PRNGKey(8)
    tree_close(agent.sample_actions(obs, key), restored.sample_actions(obs, key), 0, 0)
    agent, metrics = agent.update(data)
    restored, other = restored.update(data)
    tree_close(metrics, other, 0, 0)
    tree_close(agent.state_dict(), restored.state_dict(), 0, 0)
    if mode == 'functional_regularized':
        assert float(metrics['critic/regularization']) > 0
        tree_close(agent.network.reference_params,
                   {k: agent.network.params[k] for k in agent.network.value_keys}, 0, 0)
