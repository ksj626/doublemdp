"""Target-rule invariants across the three independent diffusion backends."""
import numpy as np
import pytest


def test_dac_functional_reference_is_hard_copied_on_declared_outer_period():
    pytest.importorskip('jax')
    from doublemdp.agents.diffusion.dac.agent import DACAgent
    from tests.helpers.native_sources import batch, tree_close
    b = batch()
    cfg = dict(hidden_dims=[8, 8], num_qs=2, num_q_samples=1, num_action_samples=1,
               T=2, ddim_step=2, lr_decay_steps=None,
               target_learning=dict(mode='functional_regularized', reference_period=2))
    agent = DACAgent.create(3, b['observations'], b['actions'], cfg)
    initial = agent.native.critic_tar.params
    agent.update(b)
    tree_close(initial, agent.native.critic_tar.params)
    _, info = agent.update(b)
    assert info['target_learning/regularizer'] > 0
    tree_close(agent.native.critic.params, agent.native.critic_tar.params)
    assert agent.counters['actor_updates'] == 2


def test_bdpo_crossq_statistics_resume_and_policy_queries_are_read_only():
    jax = pytest.importorskip('jax')
    from doublemdp.agents.diffusion.bdpo.agent import BDPOAgent, default_config
    from tests.helpers.native_sources import batch, tree_close
    b = batch()
    cfg = default_config('smoke')
    cfg.update(pretrain_steps=0, warmup_steps=0,
               target_learning=dict(mode='crossq', normalization_warmup=0))
    cfg['diffusion'].update(steps=2, mlp_hidden_dims=[8, 8])
    cfg['critic'].update(hidden_dims=[8, 8], num_samples=1, q_target='mean', update_ratio=1)
    agent = BDPOAgent.create(3, b['observations'], b['actions'], cfg)
    before = agent.q0.batch_stats
    agent.update(b)
    assert any(not np.array_equal(a, c) for a, c in zip(jax.tree_util.tree_leaves(before),
                                                       jax.tree_util.tree_leaves(agent.q0.batch_stats)))
    saved = agent.state_dict()
    agent.sample_actions(b['observations'], seed=91)
    tree_close(saved, agent.state_dict())
    restored = BDPOAgent.from_state_dict(saved)
    assert restored.q0_target is restored.q0
    assert restored.vt_target is restored.vt
    agent.update(b)
    restored.update(b)
    tree_close(agent.state_dict(), restored.state_dict())


def test_diffusion_ql_self_regularization_takes_effect_without_extra_actor_updates():
    torch = pytest.importorskip('torch')
    from doublemdp.agents.diffusion.diffusion_ql.agent import DiffusionQLAgent
    from tests.helpers.native_sources import batch
    torch.set_num_threads(1)
    b = batch()
    cfg = dict(n_timesteps=2, candidate_count=1,
               target_learning=dict(mode='self_regularized', self_regularized_steps=2))
    agent = DiffusionQLAgent.create(3, b['observations'], b['actions'], cfg)
    _, info = agent.update(b)
    assert info['target_learning/critic_steps'] == 2
    assert info['target_learning/regularizer'] > 0
    assert agent.native.critic_target is agent.native.critic
    assert agent.counters['critic_updates'] == 2
    assert agent.counters['actor_updates'] == 1


@pytest.mark.parametrize('method', ['dac', 'bdpo', 'diffusion_ql'])
def test_functional_reference_cannot_rank_policy_candidates_or_supply_actor_guidance(method, monkeypatch):
    from tests.helpers.native_sources import batch
    b = batch()
    target = dict(mode='functional_regularized', reference_period=1000)
    if method == 'diffusion_ql':
        torch = pytest.importorskip('torch')
        from doublemdp.agents.diffusion.diffusion_ql.agent import DiffusionQLAgent
        torch.set_num_threads(1)
        agent = DiffusionQLAgent.create(3, b['observations'], b['actions'],
            dict(n_timesteps=2, candidate_count=2, target_learning=target))
    elif method == 'dac':
        jax = pytest.importorskip('jax')
        from doublemdp.agents.diffusion.dac.agent import DACAgent
        agent = DACAgent.create(3, b['observations'], b['actions'],
            dict(hidden_dims=[8, 8], num_qs=2, num_q_samples=1, num_action_samples=2,
                 T=2, ddim_step=2, lr_decay_steps=None, target_learning=target))
    else:
        jax = pytest.importorskip('jax')
        from doublemdp.agents.diffusion.bdpo.agent import BDPOAgent, default_config
        cfg = default_config('smoke')
        cfg.update(pretrain_steps=0, warmup_steps=0, eval_num_samples=2, temperature=0., target_learning=target)
        cfg['diffusion'].update(steps=2, mlp_hidden_dims=[8, 8])
        cfg['critic'].update(hidden_dims=[8, 8], num_samples=1, q_target='mean', update_ratio=1)
        agent = BDPOAgent.create(3, b['observations'], b['actions'], cfg)
    expected = agent.sample_actions(b['observations'], seed=91)
    if method == 'diffusion_ql':
        with torch.no_grad():
            for parameter in agent.native.critic_target.parameters(): parameter.fill_(float('nan'))
        with agent._rng(91):
            assert np.isfinite(agent.native.sample_action(b['observations'][0])).all()
    else:
        poison = lambda params: jax.tree_util.tree_map(lambda p: np.full_like(p, np.nan), params)
        if method == 'dac':
            reference = agent.native.critic_tar
            agent.native.critic_tar = reference.replace(params=poison(reference.params))
        else:
            references = agent.q0_target, agent.vt_target
            agent.q0_target = references[0].replace(state=references[0].state.replace(params=poison(references[0].params)))
            agent.vt_target = references[1].replace(state=references[1].state.replace(params=poison(references[1].params)))
    np.testing.assert_array_equal(agent.sample_actions(b['observations'], seed=91), expected)
    trace = agent.sample_trace(b['observations'], seed=91)
    assert np.isfinite(trace.get('candidate_scores', trace.get('native_values'))).all()
    if method == 'diffusion_ql': return
    if method == 'dac':
        from doublemdp.agents.diffusion.dac.core import learner as module
        agent.native.critic_tar = reference
        original = module.jit_update_actor
        def actor_update(*args, **kwargs):
            assert args[3] is agent.native.critic
            return original(*args, **kwargs)
    else:
        from doublemdp.agents.diffusion.bdpo import agent as module
        agent.q0_target, agent.vt_target = references
        original = module.jit_update_actor
        def actor_update(*args, **kwargs):
            assert args[4] is agent.q0 and args[5] is agent.vt
            return original(*args, **kwargs)
    monkeypatch.setattr(module, 'jit_update_actor', actor_update)
    agent.update(b)
