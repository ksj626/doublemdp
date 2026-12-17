"""The score-corrected value identity, its midpoint label and the harness contracts of fake_dmd."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from doublemdp.agents.flow.fake_dmd.agent import FakeDMDAgent
from doublemdp.agents.flow.fake_dmd.native import midpoint_step, score
from doublemdp.evaluation.bellman import current_q
from doublemdp.experiments.planning import resolved_configuration
from doublemdp.training.runner import account_update, empty_accounting

SMALL = dict(actor_hidden_dims=(16, 16), value_hidden_dims=(16, 16), flow_steps=4, behavior_pretrain_steps=2)


def batch(n=32, seed=0):
    r = np.random.RandomState(seed)
    return dict(observations=r.normal(size=(n, 3)).astype('f'), actions=r.uniform(-1, 1, (n, 2)).astype('f'),
                next_observations=r.normal(size=(n, 3)).astype('f'), rewards=r.normal(size=n).astype('f'),
                masks=(r.uniform(size=n) > .2).astype('f'))


def gaussian_velocity(mean):
    """Flow-matching velocity of N(mean, 1) under x_u = u a + (1-u) eps."""
    return lambda x, u: mean + (2 * u - 1) * (x - u * mean) / (u ** 2 + (1 - u) ** 2)


def corrected_value(m, x, index, steps=10, alpha=1.):
    """W_t(x) by the midpoint recursion along the student flow of N(m,1) against mu=N(0,1), with Q(a)=a."""
    fake, behavior = gaussian_velocity(m), gaussian_velocity(0.)
    total = 0.
    for i in range(index, steps):
        x, correction = midpoint_step(fake, behavior, x, jnp.full_like(x, i / steps), 1 / steps, jnp.ones_like(x))
        total = total + alpha / steps * correction
    return (x[:, 0] + total).sum()


@pytest.mark.parametrize('m', [1., .5, 2.])
@pytest.mark.parametrize('index', [3, 5, 8])
def test_corrected_value_gradient_is_the_transported_clean_ratio(m, index):
    """grad W_t / alpha = grad V_t / alpha + grad r_t - grad (r_1 o C_t) = 1/l + t m / l^2 - m / l."""
    t = index / 10
    l = np.sqrt(t ** 2 + (1 - t) ** 2)
    x = jnp.array([[-1.], [.3], [1.5]])
    grad = jax.grad(lambda y: corrected_value(m, y, index))(x)
    np.testing.assert_allclose(grad, 1 / l + t * m / l ** 2 - m / l, atol=.02)


def test_the_design_example_corrects_the_noisy_score_gap_to_zero():
    """m=1, t=.5: the uncorrected gap S_q - S_mu - grad V / alpha is 1 - sqrt 2 and the corrected one is 0."""
    x, t = jnp.array([[.4]]), jnp.array([[.5]])
    gap = score(gaussian_velocity(1.)(x, t), x, t) - score(gaussian_velocity(0.)(x, t), x, t)
    assert float(gap[0, 0] - 1 / np.sqrt(.5)) == pytest.approx(1 - np.sqrt(2), abs=1e-6)
    grad = jax.grad(lambda y: corrected_value(1., y, 5))(x)
    assert abs(float(gap[0, 0] - grad[0, 0])) < .01


def test_exact_and_hutchinson_divergence_of_the_velocity_difference():
    """Linear fields: c = tr(A - B) + ((A - B) mid) . S_mu(mid); Hutchinson is unbiased for it."""
    r = np.random.RandomState(3)
    a, b = jnp.asarray(r.normal(size=(3, 3)), jnp.float32), jnp.asarray(r.normal(size=(3, 3)), jnp.float32)
    fake, behavior = (lambda x, u: x @ a.T), (lambda x, u: x @ b.T)
    x, t, h = jnp.asarray(r.normal(size=(1, 3)), jnp.float32), jnp.full((1, 1), .4), .2
    mid = x + h / 2 * fake(x, t)
    expected = jnp.trace(a - b) + ((mid @ (a - b).T) * score(mid @ b.T, mid, t + h / 2)).sum(-1)
    x_next, exact = midpoint_step(fake, behavior, x, t, h)
    np.testing.assert_allclose(exact, expected, rtol=1e-5)
    np.testing.assert_allclose(x_next, x + h * mid @ a.T, rtol=1e-6)
    probes = jax.random.rademacher(jax.random.PRNGKey(0), (20000, 3), jnp.float32)
    many = jnp.broadcast_to(x, probes.shape)
    _, estimate = midpoint_step(fake, behavior, many, jnp.full((20000, 1), .4), h, probes)
    np.testing.assert_allclose(estimate.mean(), expected[0], atol=.05 * float(jnp.abs(a - b).sum()))


def changed(before, after):
    return {name for name in before if not name.startswith('modules_target_')
            and any(np.any(np.asarray(x) != np.asarray(y)) for x, y in
                   zip(jax.tree_util.tree_leaves(before[name]), jax.tree_util.tree_leaves(after[name])))}


def test_behavior_pretrains_then_freezes_and_the_actor_steps_every_interval():
    data = batch()
    note = dict(SMALL, freeze_behavior=True, actor_warmstart=False)   # the note's schedule
    agent = FakeDMDAgent.create(1, data['observations'], data['actions'], dict(note, actor_interval=2))
    counts = empty_accounting()
    for step in range(1, 7):
        before = agent.network.params
        agent, metrics = agent.update(data)
        account_update(counts, 'fake_dmd', agent, data, {k: float(v) for k, v in metrics.items()}, {})
        pretraining, active = step <= 2, step > 2 and step % 2 == 0
        expected = ({'modules_behavior_velocity'} if pretraining else
                    {'modules_value', 'modules_critic', 'modules_fake_velocity'} | ({'modules_actor'} if active else set()))
        assert changed(before, agent.network.params) == expected
        assert metrics['accounting/actor_updates'] == active
    assert {k: counts[k] for k in ('behavior_updates', 'critic_updates', 'value_updates', 'actor_updates')} == dict(
        behavior_updates=2, critic_updates=4, value_updates=4, actor_updates=2)
    copied = FakeDMDAgent.create(1, data['observations'], data['actions'], dict(note, lr=1e-12))
    for _ in range(3):
        copied, metrics = copied.update(data)
    params = copied.network.params
    jax.tree_util.tree_map(lambda q, m: np.testing.assert_allclose(q, m, atol=1e-6),
                           params['modules_fake_velocity'], params['modules_behavior_velocity'])
    assert float(metrics['actor/score_gap_norm']) < 1e-4    # v_q = v_mu at release


def test_warmstart_distills_the_behavior_flow_and_unfrozen_behavior_keeps_training():
    data = batch()
    agent = FakeDMDAgent.create(2, data['observations'], data['actions'],
                                dict(SMALL, actor_warmstart=True, freeze_behavior=False))
    counts = empty_accounting()
    losses = []
    for step in range(1, 4):
        before = agent.network.params
        agent, metrics = agent.update(data)
        account_update(counts, 'fake_dmd', agent, data, {k: float(v) for k, v in metrics.items()}, {})
        expected = {'modules_behavior_velocity', 'modules_actor'} if step <= 2 else {
            'modules_value', 'modules_critic', 'modules_fake_velocity', 'modules_behavior_velocity'}
        assert changed(before, agent.network.params) == expected
        losses.append(float(metrics['actor/warmstart_loss']))
    assert losses[0] > 0 and losses[2] == 0 and counts['actor_updates'] == 2 and counts['behavior_updates'] == 3


def test_the_clean_critic_bootstraps_through_the_student():
    data = batch()
    agent = FakeDMDAgent.create(5, data['observations'], data['actions'], dict(SMALL, behavior_pretrain_steps=1))
    moved = jax.tree_util.tree_map(lambda p: p + .3, agent.native.network.params['modules_actor'])
    shifted = agent.replace(native=agent.native.replace(network=agent.network.replace(
        params={**agent.network.params, 'modules_actor': moved})))
    results = []
    for candidate in (agent, shifted):
        for _ in range(2):
            candidate, _ = candidate.update(data)
        results.append(candidate.network.params['modules_critic'])
    assert not all(np.array_equal(x, y) for x, y in zip(*map(jax.tree_util.tree_leaves, results)))


def test_train_sample_restore_trace_and_cost():
    data = batch()
    agent = FakeDMDAgent.create(3, data['observations'], data['actions'], SMALL)
    for _ in range(4):
        agent, metrics = agent.update(data)
    assert int(agent.updates) == 4 and all(np.isfinite(np.asarray(v)).all() for v in metrics.values())
    actions = np.asarray(agent.sample_actions(data['observations'], 5))
    assert actions.shape == (32, 2) and np.abs(actions).max() <= 1
    assert np.asarray(agent.sample_actions(data['observations'][0], 5)).shape == (2,)
    restored = FakeDMDAgent.from_state_dict(agent.state_dict())
    np.testing.assert_array_equal(actions, restored.sample_actions(data['observations'], 5))
    trace = agent.sample_trace(data['observations'][0], 9)
    np.testing.assert_allclose(trace['actions'], agent.sample_actions(data['observations'][0], 9), atol=1e-6)
    np.testing.assert_allclose(trace['actions'], np.clip(trace['raw_actions'], -1, 1), atol=1e-6)
    assert agent.inference_cost() == dict(candidate_count=1, actor_calls=1, nfe=1, critic_evaluations=0,
                                          critic_ensemble_size=2, action_chunk_length=1)
    values = current_q(agent, agent.method, data['observations'], data['actions'])
    np.testing.assert_allclose(values, agent.native.action_value(data['observations'], data['actions']), rtol=1e-6)
    exact = FakeDMDAgent.create(3, data['observations'], data['actions'], dict(SMALL, divergence='exact'))
    for _ in range(3):
        exact, metrics = exact.update(data)
    assert all(np.isfinite(np.asarray(v)).all() for v in metrics.values())


def test_resolved_configurations_and_validation():
    cube = resolved_configuration('fake_dmd', 'ogbench:cube-double-play-singletask-task2-v0', base=dict(steps=50000),
                                  action_chunk_length=5)['config']
    assert cube['action_chunk_port']['horizon'] == 5 and cube['metadata']['candidate_count'] == 1
    assert cube['agent']['discount'] == pytest.approx(.99 ** 5) and cube['agent']['behavior_pretrain_steps'] == 10000
    assert (cube['agent']['alpha'], cube['agent']['actor_interval']) == (1., 2)
    assert not cube['agent']['freeze_behavior'] and cube['agent']['actor_warmstart']
    humanoid = resolved_configuration('fake_dmd', 'ogbench:humanoidmaze-medium-navigate-singletask-task2-v0',
                                      base=dict(steps=2))['config']
    assert humanoid['agent']['discount'] == .995 and humanoid['agent']['behavior_pretrain_steps'] == 1
    data = batch()
    for bad in (dict(alpha=0.), dict(behavior_pretrain_steps=0), dict(divergence='mc'), dict(flow_steps=1),
                dict(q_agg='max'), dict(actor_interval=0), dict(actor_ema=1.), dict(target_learning=dict(mode='crossq')),
                dict(actor_warmstart=1), dict(freeze_behavior=0)):
        with pytest.raises(ValueError):
            FakeDMDAgent.create(0, data['observations'], data['actions'], dict(SMALL, **bad))


def test_deployment_uses_the_polyak_averaged_generator():
    data = batch()
    agent = FakeDMDAgent.create(4, data['observations'], data['actions'],
                                dict(SMALL, actor_ema=.75, actor_interval=1, behavior_pretrain_steps=1))
    agent, _ = agent.update(data)
    before = agent.native.network.params['modules_actor_ema']
    agent, _ = agent.update(data)
    params = agent.native.network.params
    jax.tree_util.tree_map(lambda new, online, old: np.testing.assert_allclose(new, .25 * online + .75 * old,
                                                                               rtol=1e-6, atol=1e-7),
                           params['modules_actor_ema'], params['modules_actor'], before)
    trace = agent.sample_trace(data['observations'][0], 9)
    raw = agent.network.select('actor')(data['observations'][0], trace['noise'], jnp.ones((1,)),
                                        params={**params, 'modules_actor': params['modules_actor_ema']})
    np.testing.assert_allclose(trace['raw_actions'], raw, atol=1e-6)


def test_pixel_observations_train_per_network_encoders_and_resume():
    r = np.random.RandomState(281)
    obs = {'pixels': r.randint(0, 256, (3, 8, 8, 3), dtype=np.uint8), 'state': r.normal(size=(3, 2)).astype('f')}
    nxt = {'pixels': r.randint(0, 256, (3, 8, 8, 3), dtype=np.uint8), 'state': r.normal(size=(3, 2)).astype('f')}
    data = dict(observations=obs, next_observations=nxt, actions=r.uniform(-1, 1, (3, 2)).astype('f'),
                rewards=np.array([0., 1., -.3], 'f'), masks=np.array([1., 0., 1.], 'f'))
    config = dict(actor_hidden_dims=(8, 8), value_hidden_dims=(8, 8), flow_steps=2, time_embed_dim=4,
                  actor_interval=1, behavior_pretrain_steps=1)
    agent = FakeDMDAgent.create(8, obs, data['actions'], config)
    assert agent.config['image_port'] == 'new_per_network_cnn'
    before = agent.network.params
    for _ in range(2):
        agent, metrics = agent.update(data)
    assert all(np.isfinite(np.asarray(v)).all() for v in metrics.values())
    old = dict(jax.tree_util.tree_flatten_with_path(before)[0])
    trained = {path[0].key for path, x in jax.tree_util.tree_flatten_with_path(agent.network.params)[0]
               if 'ImageEncoder' in str(path) and np.any(np.asarray(x) != np.asarray(old[path]))}
    assert {'modules_actor', 'modules_behavior_velocity', 'modules_fake_velocity', 'modules_critic',
            'modules_value'} <= trained
    flipped = dict(obs, pixels=255 - obs['pixels'])
    assert not np.allclose(agent.sample_actions(obs, 4), agent.sample_actions(flipped, 4))
    restored = FakeDMDAgent.from_state_dict(agent.state_dict())
    np.testing.assert_array_equal(agent.sample_actions(obs, 66), restored.sample_actions(obs, 66))
