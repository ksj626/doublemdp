"""Objectives, phases, and harness contracts of the three offline DMD agents."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from doublemdp.agents.common.chunk import ChunkAgent
from doublemdp.agents.flow.ce_dmd.agent import CEDMDAgent
from doublemdp.agents.flow.direct_dmd.agent import DirectDMDAgent
from doublemdp.agents.flow.dmd import exp_linear, exp_term, ratio_fit, soft_loss
from doublemdp.agents.flow.e_dmd.agent import EDMDAgent
from doublemdp.evaluation.bellman import NO_ACTION_VALUE, current_q
from doublemdp.experiments.planning import resolved_configuration

TAU = .7
SMALL = dict(actor_hidden_dims=(16, 16), value_hidden_dims=(16, 16), temperature=TAU, actor_ema=0.)


def batch(n=32, seed=0):
    r = np.random.RandomState(seed)
    return dict(observations=r.normal(size=(n, 3)).astype('f'), actions=r.uniform(-1, 1, (n, 2)).astype('f'),
                next_observations=r.normal(size=(n, 3)).astype('f'), rewards=r.normal(size=n).astype('f'),
                masks=(r.uniform(size=n) > .2).astype('f'))


def test_soft_loss_minimizer_and_bounded_exponential():
    y, weights = jnp.array([1., 2., 4.]), jnp.array([.5, .3, .2])
    best = TAU * jnp.log(jnp.sum(weights * jnp.exp(y / TAU)))
    slope = jax.grad(lambda h: jnp.sum(weights * soft_loss(h, y, TAU, 50.)))(best)
    assert abs(float(slope)) < 1e-5
    # Linear continuation above the clip keeps the value and slope continuous.
    np.testing.assert_allclose(exp_linear(jnp.array([1., 3.]), 3.), jnp.exp(jnp.array([1., 3.])), rtol=1e-6)
    left, right = (jax.grad(lambda z: exp_linear(z, 3.))(3. + d) for d in (-1e-4, 1e-4))
    assert float(right) == pytest.approx(np.exp(3.)) and float(left) == pytest.approx(np.exp(3.), rel=1e-3)


def test_conditional_dual_removes_jensen_bias_of_stochastic_targets():
    outcomes, h = jnp.array([-1., 3.]), .2          # Y given (s,a): mean Q=1
    q = outcomes.mean()
    log_w = jnp.linspace(-4, 4, 20001)
    dual = jax.vmap(lambda l: exp_term(outcomes, h, TAU, 50., l).mean())(log_w).max() + TAU
    assert float(dual) == pytest.approx(float(TAU * jnp.exp((q - h) / TAU)), rel=1e-4)
    direct = (exp_term(outcomes, h, TAU, 50.) + TAU).mean()
    assert float(direct) > float(dual) * 1.5      # E e^{Y/tau} exceeds e^{Q/tau}


def test_population_optima_of_energy_classifier_and_ratio_objectives():
    """Discrete actions a, latents x with kernel K(x|a) at one fixed (s,t)."""
    mu, q_student = jnp.array([.5, .3, .2]), jnp.array([.1, .2, .7])
    value = jnp.array([0., 1., -.5])
    kernel = jnp.array([[.7, .2, .1, 0.], [.1, .6, .2, .1], [0., .2, .3, .5]])
    z = jnp.sum(mu * jnp.exp(value / TAU))
    teacher = mu * jnp.exp(value / TAU) / z
    mu_t, p_t, q_t = mu @ kernel, teacher @ kernel, q_student @ kernel
    m_t = (mu * jnp.exp(value / TAU)) @ kernel

    # B: U_t solves the soft regression on the posterior mu(a|x); D_t is log(mu_t/q_t).
    posterior = mu[:, None] * kernel / mu_t
    energy = TAU * jnp.log(jnp.sum(posterior * jnp.exp(value[:, None] / TAU), 0))
    np.testing.assert_allclose(energy + TAU * jnp.log(mu_t / q_t), TAU * jnp.log(z) + TAU * jnp.log(p_t / q_t), rtol=1e-5)

    # C: E[l_F] over x_G~q_t and (a, x_D)~mu*K is stationary at F=T V+tau*log(p_t/q_t).
    def expected(f):
        data = jnp.sum(mu[:, None] * kernel * exp_term(value[:, None], f[None], TAU, 50.))
        return jnp.sum(q_t * f) + data
    optimum = TAU * jnp.log(m_t / q_t)
    np.testing.assert_allclose(optimum, TAU * jnp.log(z) + TAU * jnp.log(p_t / q_t), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(jax.grad(expected)(optimum), 0., atol=1e-6)
    # C2's backup keeps -tau and equals T V - tau*KL(q_t || p_t).
    kl = jnp.sum(q_t * jnp.log(q_t / p_t))
    assert float(expected(optimum)) == pytest.approx(float(TAU * jnp.log(z) - TAU * kl), rel=1e-5)


def test_direct_ratio_fit_keeps_the_minimizer_that_clipped_l_f_loses():
    """Two latents at t->0 with q_t/mu_t = 1000 > e^5 on the second."""
    mu, q_t, value = jnp.array([.9995, .0005]), jnp.array([.5, .5]), jnp.array([0., 1.])
    optimum = TAU * jnp.log(mu * jnp.exp(value / TAU) / q_t)
    baseline = TAU * jnp.log(jnp.sum(mu * jnp.exp(value / TAU)))
    clipped = jax.grad(lambda f: jnp.sum(q_t * f + mu * exp_term(value, f, TAU, 5.)))
    assert float(clipped(optimum - jnp.array([0., 100.]))[1]) > 0      # l_F still falls as F -> -inf

    def fitted(f):      # x_G ~ q_t enters only the student term, (a, x_D) ~ mu only the data term
        return jnp.sum(q_t * ratio_fit(f, 0., -jnp.inf, baseline, TAU, 5.) + mu * ratio_fit(baseline, f, value, baseline, TAU, 5.))
    np.testing.assert_allclose(jax.grad(fitted)(optimum), 0., atol=1e-6)
    assert float(jax.grad(fitted)(optimum - jnp.array([0., 100.]))[1]) < 0
    slope = jax.grad(lambda f: ratio_fit(baseline, f, 50., baseline, TAU, 5.))(baseline - 1e3)
    assert float(slope) == pytest.approx(-np.exp(5.))                  # per-example slopes stay below e^clip


VARIANTS = [(CEDMDAgent, dict(behavior_pretrain_steps=2)), (EDMDAgent, {}), (EDMDAgent, dict(stochastic_dual=True)),
            (DirectDMDAgent, {}), (DirectDMDAgent, dict(value_backup='intermediate')),
            (DirectDMDAgent, dict(stochastic_dual=True, value_backup='intermediate'))]


@pytest.mark.parametrize(('cls', 'extra'), VARIANTS)
def test_train_sample_restore_and_trace(cls, extra):
    data = batch()
    agent = cls.create(3, data['observations'], data['actions'], dict(SMALL, **extra))
    requirements = agent.batch_requirements() if cls is DirectDMDAgent else None
    assert (requirements is not None) == (extra.get('value_backup') == 'intermediate')
    for step in range(4):
        agent, metrics = agent.update({'actor': data, 'value': batch(seed=step + 1)} if requirements else data)
    assert int(agent.updates) == 4 and all(np.isfinite(np.asarray(v)).all() for v in metrics.values())
    actions = np.asarray(agent.sample_actions(data['observations'], 5))
    assert actions.shape == (32, 2) and np.abs(actions).max() <= 1
    assert np.asarray(agent.sample_actions(data['observations'][0], 5)).shape == (2,)
    np.testing.assert_array_equal(actions, cls.from_state_dict(agent.state_dict()).sample_actions(data['observations'], 5))
    trace = agent.sample_trace(data['observations'][0], 9)
    np.testing.assert_allclose(trace['actions'], agent.sample_actions(data['observations'][0], 9), atol=1e-6)
    np.testing.assert_allclose(trace['actions'], np.clip(trace['raw_actions'], -1, 1), atol=1e-6)
    assert agent.inference_cost() == dict(candidate_count=1, actor_calls=1, nfe=1, critic_evaluations=0,
                                          critic_ensemble_size=2, action_chunk_length=1)


def changed(before, after):
    return {name for name in before
            if any(np.any(np.asarray(x) != np.asarray(y)) for x, y in
                   zip(jax.tree_util.tree_leaves(before[name]), jax.tree_util.tree_leaves(after[name])))}


def test_ce_dmd_pretrains_then_freezes_the_behavior_score():
    data = batch()
    agent = CEDMDAgent.create(1, data['observations'], data['actions'], dict(SMALL, behavior_pretrain_steps=2))
    common = {'modules_critic', 'modules_value', 'modules_energy', 'modules_target_value'}
    for step in range(4):
        before = agent.network.params
        agent, metrics = agent.update(data)
        pretraining = step < 2
        expected = common | ({'modules_behavior_score'} if pretraining else {'modules_student_score', 'modules_actor'})
        assert changed(before, agent.network.params) == expected
        assert metrics['accounting/behavior_updates'] == pretraining
        assert metrics['accounting/actor_updates'] == (not pretraining)
    # The student score was copied from the frozen behavior score at the switch.
    copied = CEDMDAgent.create(1, data['observations'], data['actions'],
                               dict(SMALL, behavior_pretrain_steps=2, lr=1e-12))
    for _ in range(3):
        copied, _ = copied.update(data)
    jax.tree_util.tree_map(lambda s, b: np.testing.assert_allclose(s, b, atol=1e-6),
                           copied.network.params['modules_student_score'], copied.network.params['modules_behavior_score'])


@pytest.mark.parametrize(('cls', 'expected'), [
    (EDMDAgent, {'modules_value', 'modules_energy', 'modules_classifier', 'modules_actor'}),
    (DirectDMDAgent, {'modules_value', 'modules_ratio', 'modules_actor'})])
def test_each_group_updates_its_networks_after_the_actor_warmup_and_value_target_is_polyak(cls, expected):
    data = batch()
    agent = cls.create(2, data['observations'], data['actions'],
                       dict(SMALL, tau=.25, actor_warmup_steps=1, actor_interval=2))
    for step in range(1, 5):  # warm-up at step 1, then the actor steps on even updates only
        before, adam = agent.network.params, agent.network.opt_state['actor']
        agent, metrics = agent.update(data)
        after, active = agent.network.params, step % 2 == 0
        assert metrics['accounting/actor_updates'] == active
        assert changed(before, after) == expected - ({'modules_actor'} if not active else set()) | {'modules_target_value'}
        assert changed({'actor': adam}, {'actor': agent.network.opt_state['actor']}) == ({'actor'} if active else set())
        jax.tree_util.tree_map(
            lambda new, online, old: np.testing.assert_allclose(new, .25 * online + .75 * old, rtol=1e-6, atol=1e-7),
            after['modules_target_value'], after['modules_value'], before['modules_target_value'])


def test_intermediate_backup_samples_an_independent_value_batch_through_the_chunk_port():
    from tests.training.test_chunk_port import source
    data = source()
    actions = np.zeros((1, 5), np.float32)
    base = DirectDMDAgent.create(0, data.read(np.array([0]))['observations'], actions,
                                 dict(SMALL, value_backup='intermediate', batch_size=8))
    agent = ChunkAgent(base, 'direct_dmd', 5, 1, .9)
    sampled = agent.sample_batch(data, 8)
    assert set(sampled) == {'actor', 'value'} and sampled['actor']['actions'].shape == (8, 5)
    assert not np.array_equal(sampled['actor']['observations'], sampled['value']['observations'])
    agent, metrics = agent.update(sampled)
    assert np.isfinite(metrics['value/backup']) and agent.sample_actions(np.zeros((2, 1), 'f'), 3).shape == (2, 5, 1)


def test_bellman_probe_action_values():
    data = batch()
    assert 'direct_dmd' in NO_ACTION_VALUE
    for cls in (CEDMDAgent, EDMDAgent):
        agent = cls.create(0, data['observations'], data['actions'], SMALL)
        values = current_q(agent, agent.method, data['observations'], data['actions'])
        np.testing.assert_allclose(values, agent.native.action_value(data['observations'], data['actions']), rtol=1e-6)
    energy = agent.native.energy(data['observations'], data['actions'], jnp.zeros((32, 1)))
    np.testing.assert_allclose(values, energy, rtol=1e-6)


def test_resolved_configurations_and_validation():
    task = 'ogbench:cube-double-play-singletask-task2-v0'
    for method in ('ce_dmd', 'e_dmd', 'direct_dmd'):
        config = resolved_configuration(method, task, base=dict(steps=50000), action_chunk_length=5)['config']
        assert config['action_chunk_port']['horizon'] == 5 and config['metadata']['candidate_count'] == 1
        assert config['agent']['discount'] == pytest.approx(.99 ** 5)
        warmup = 'behavior_pretrain_steps' if method == 'ce_dmd' else 'actor_warmup_steps'
        assert config['agent'][warmup] == dict(ce_dmd=10000, e_dmd=0, direct_dmd=0)[method]
    data = batch()
    for cls, bad in ((CEDMDAgent, dict(target_learning=dict(mode='crossq'))), (EDMDAgent, dict(temperature=0.)),
                     (EDMDAgent, dict(actor_warmup_steps=-1)), (DirectDMDAgent, dict(actor_interval=0)),
                     (DirectDMDAgent, dict(value_backup='policy')), (DirectDMDAgent, dict(t_min=.5, t_max=.4))):
        with pytest.raises(ValueError):
            cls.create(0, data['observations'], data['actions'], dict(SMALL, **bad))


@pytest.mark.parametrize(('cls', 'extra'), [(CEDMDAgent, dict(behavior_pretrain_steps=0)),
                                            (EDMDAgent, dict(actor_warmup_steps=0, actor_interval=1)),
                                            (DirectDMDAgent, dict(actor_warmup_steps=0, actor_interval=1))])
def test_deployment_uses_the_polyak_averaged_actor(cls, extra):
    from doublemdp.agents.flow.dmd import policy
    data = batch()
    agent = cls.create(4, data['observations'], data['actions'], dict(SMALL, actor_ema=.75, **extra))
    before = agent.native.network.params['modules_actor_ema']
    agent, _ = agent.update(data)
    params = agent.native.network.params
    jax.tree_util.tree_map(lambda new, online, old: np.testing.assert_allclose(new, .25 * online + .75 * old, rtol=1e-6, atol=1e-7),
                           params['modules_actor_ema'], params['modules_actor'], before)
    trace = agent.sample_trace(data['observations'][0], 9)
    native = agent.native
    expected = policy(native.network, native.config, data['observations'][0], trace['noise'],
                      {**params, 'modules_actor': params['modules_actor_ema']})
    np.testing.assert_allclose(trace['raw_actions'], expected, atol=1e-6)
