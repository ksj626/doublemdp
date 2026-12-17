"""Identities, the copied Q-Flow teacher and harness contracts of the four Q-Flow DMD agents."""
import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from doublemdp.agents.flow import adapters
from doublemdp.agents.flow.direct_qflow_dmd.agent import DirectQFlowDMDAgent
from doublemdp.agents.flow.fm_dmd.agent import FMDMDAgent
from doublemdp.agents.flow.local_dmd.agent import LocalDMDAgent
from doublemdp.agents.flow.paired_dmd.agent import PairedDMDAgent
from doublemdp.agents.flow.qflow_dmd import (bridge, generator, local_actor_loss, local_direction, paired_correction,
                                             proxy_direction, teacher_step)
from doublemdp.evaluation.bellman import current_q
from doublemdp.experiments.planning import resolved_configuration

SMALL = dict(actor_hidden_dims=(16, 16), value_hidden_dims=(16, 16), flow_steps=4)
AGENTS = [(FMDMDAgent, dict(behavior_pretrain_steps=2)), (LocalDMDAgent, {}), (PairedDMDAgent, {}),
          (DirectQFlowDMDAgent, {})]


def batch(n=32, seed=0):
    r = np.random.RandomState(seed)
    return dict(observations=r.normal(size=(n, 3)).astype('f'), actions=r.uniform(-1, 1, (n, 2)).astype('f'),
                next_observations=r.normal(size=(n, 3)).astype('f'), rewards=r.normal(size=n).astype('f'),
                masks=(r.uniform(size=n) > .2).astype('f'))


class Fixture:
    """Stand-in network for the K=2 fixtures: T_0(x)=.5x+.2, T_1(x)=P_2(1.2x-.1), G_1=.3z+.1, G_2=.4z+.05."""

    def select(self, name):
        def velocity(obs, x, t, **kwargs):      # x + v/K = T_i(x) before the final clip
            return 2 * (jnp.where(t < .25, .5 * x + .2, 1.2 * x - .1) - x)

        def actor(obs, z, t, **kwargs):          # (1-t)z + t g = G_i(z)
            return jnp.where(t < .75, -.4 * z + .2, .4 * z + .05)
        return dict(actor_bc_flow=velocity, actor=actor)[name]


CFG = dict(flow_steps=2)


def q_bar(x):
    return 2 * x - x ** 2


def t_one(x):
    return jnp.clip(1.2 * x - .1, -1, 1)


def at(fn, value, index):
    """Apply a per-row kernel to one scalar coordinate."""
    return fn(Fixture(), CFG, jnp.zeros((1, 1)), jnp.array([[value]]), jnp.array([index]))[0, 0]


def test_generator_starts_at_the_seed_and_the_pair_lives_at_the_destination_time():
    z = jnp.array([[.3], [-.7]])
    np.testing.assert_array_equal(generator(Fixture(), CFG, jnp.zeros((2, 1)), z, jnp.array([0, 0])), z)
    teacher = teacher_step(Fixture(), CFG, jnp.zeros((2, 1)), generator(Fixture(), CFG, jnp.zeros((2, 1)), z,
                                                                          jnp.array([1, 1])), jnp.array([1, 1]))
    student = generator(Fixture(), CFG, jnp.zeros((2, 1)), z, jnp.array([2, 2]))
    assert np.abs(teacher).max() <= 1 and np.abs(student).max() <= 1


def test_paired_bootstrap_fixture_p5():
    """Design 03's enumerated fixture: the paired estimate equals the full-rollout mean 0.1704."""
    seeds = (-.5, .5)
    full = np.mean([q_bar(t_one(.5 * z + .2)) for z in seeds])
    plugin = np.mean([q_bar(.4 * z + .05) for z in seeds])
    assert full == pytest.approx(.1704, abs=1e-4) and plugin == pytest.approx(.0575, abs=1e-4)

    def estimate(shift):
        def step_value(obs, x, index):         # U_bar_K = Q_bar by dispatch; U_bar_1 = Q_bar o T_1 (+ shift x)
            return jnp.where(index >= 2, q_bar(x[:, 0]), q_bar(t_one(x[:, 0])) + shift * x[:, 0])
        raw, values = {0: [], 1: []}, []
        for z, z_b, j in itertools.product(seeds, seeds, (0, 1)):
            start = generator(Fixture(), CFG, jnp.zeros((1, 1)), jnp.array([[z]]), jnp.array([j]))
            pair = dict(index=jnp.array([j]),
                        teacher=teacher_step(Fixture(), CFG, jnp.zeros((1, 1)), start, jnp.array([j])),
                        student=generator(Fixture(), CFG, jnp.zeros((1, 1)), jnp.array([[z]]), jnp.array([j + 1])))
            correction = float(paired_correction(step_value, CFG, jnp.zeros((1, 1)), pair)[0])
            raw[j].append(correction / 2)
            values.append(float(q_bar(.4 * z_b + .05)) + correction)
        return np.mean(raw[0]), np.mean(raw[1]), np.mean(values)
    zero, one, paired = estimate(0.)
    assert (zero, one, paired) == pytest.approx((.1632, -.0503, .1704), abs=1e-4)
    assert estimate(.2)[2] == pytest.approx(.1904, abs=1e-4)


def test_logged_bridge_fixture_a2():
    """Design 04's fixture: averaging A2 over I recovers Q(T_1(T_0(-0.4))) = -0.21 at k=0, 0.0396 at k=1."""
    a, eps, steps = jnp.array([[.6]]), jnp.array([[-.4]]), 2
    exact = {1: lambda x: q_bar(t_one(x)), 2: q_bar}
    reward = float(q_bar(.6))
    assert float(bridge(a, eps, jnp.array([1]), steps)[0, 0]) == pytest.approx(.1)

    def target(k, inner):
        x = bridge(a, eps, jnp.array([inner]), steps)
        advanced = teacher_step(Fixture(), CFG, jnp.zeros((1, 1)), x, jnp.array([inner]))[0, 0]
        logged = bridge(a, eps, jnp.array([inner + 1]), steps)[0, 0]
        return reward + (steps - k) * float(exact[inner + 1](advanced) - exact[inner + 1](logged))
    draws = [target(0, 0), target(0, 1)]
    assert draws == pytest.approx([.3408, -.7608], abs=1e-4)
    assert np.mean(draws) == pytest.approx(float(q_bar(t_one(.5 * -.4 + .2))), abs=1e-6)
    assert np.mean(draws) == pytest.approx(-.21, abs=1e-6) and target(1, 1) == pytest.approx(.0396, abs=1e-6)


def test_local_and_proxy_directions_have_the_reverse_kl_gradient():
    # Local DMD with exact scores: A~N(1,1), B~N(m,1), blur sigma: d/dm = (m-1)/(1+sigma^2).
    sigma, m = .1, 0.

    class Scores:
        def select(self, name):
            centre = 1. if name == 'score_teacher' else m
            return lambda obs, y, t: sigma * (y - centre) / (1 + sigma ** 2)
    pair = dict(index=jnp.zeros(3, jnp.int32), y_minus=jnp.array([[-1.], [0.], [2.]]))
    direction = local_direction(Scores(), dict(flow_steps=2, blur_sigma=sigma), jnp.zeros((3, 1)), pair)
    np.testing.assert_allclose(direction, -0.990099, atol=1e-6)
    # fm_dmd with oracle scores before noising, target N(1,1), student N(m,1): t^2(m-1)/(t^2+(1-t)^2).
    t, y = .5, jnp.array([[-.3], [.8]])
    var = t ** 2 + (1 - t) ** 2
    behavior, student = (1 - t) * (y - t) / var, (1 - t) * (y - t * m) / var
    direction = proxy_direction(behavior, student, jnp.zeros_like(y), t, 1.)
    np.testing.assert_allclose(t * direction, -.5, atol=1e-6)    # chain rule supplies t once


def test_teacher_is_the_qflow_kernel():
    """With equal initial teacher weights and RNG, local_dmd's teacher follows adapters.QFlowAgent exactly."""
    data = batch()
    common = dict(actor_hidden_dims=(16, 16), value_hidden_dims=(16, 16), flow_steps=4, use_time_embed=True,
                  time_embed_dim=16, guidance_lambda=2.)
    qflow = adapters.QFlowAgent.create(7, data['observations'], data['actions'], dict(common, num_ensembles=2))
    local = LocalDMDAgent.create(3, data['observations'], data['actions'], dict(common, num_qs=2))
    names = ('critic', 'target_critic', 'tc_critic', 'target_tc_critic', 'actor_bc_flow')
    params = {**local.network.params, **{f'modules_{n}': qflow.network.params[f'modules_{n}'] for n in names}}
    network = local.network.replace(params=params)
    local = local.replace(native=local.native.replace(rng=qflow.native.rng, network=network))
    for _ in range(3):
        qflow, _ = qflow.update(data)
        local, _ = local.update(data)
    for n in names:
        jax.tree_util.tree_map(lambda x, y: np.testing.assert_allclose(x, y, rtol=2e-5, atol=2e-6),
                               local.network.params[f'modules_{n}'], qflow.network.params[f'modules_{n}'])


@pytest.mark.parametrize(('cls', 'extra'), AGENTS)
def test_train_sample_restore_trace_and_cost(cls, extra):
    data = batch()
    agent = cls.create(3, data['observations'], data['actions'], dict(SMALL, **extra))
    for _ in range(4):
        agent, metrics = agent.update(data)
    assert int(agent.updates) == 4 and all(np.isfinite(np.asarray(v)).all() for v in metrics.values())
    actions = np.asarray(agent.sample_actions(data['observations'], 5))
    assert actions.shape == (32, 2) and np.abs(actions).max() <= 1
    assert np.asarray(agent.sample_actions(data['observations'][0], 5)).shape == (2,)
    restored = cls.from_state_dict(agent.state_dict())
    np.testing.assert_array_equal(actions, restored.sample_actions(data['observations'], 5))
    trace = agent.sample_trace(data['observations'][0], 9)
    np.testing.assert_allclose(trace['actions'], agent.sample_actions(data['observations'][0], 9), atol=1e-6)
    np.testing.assert_allclose(trace['actions'], np.clip(trace['raw_actions'], -1, 1), atol=1e-6)
    assert agent.inference_cost() == dict(candidate_count=1, actor_calls=1, nfe=1, critic_evaluations=0,
                                          critic_ensemble_size=2, action_chunk_length=1)
    values = current_q(agent, agent.method, data['observations'], data['actions'])
    np.testing.assert_allclose(values, agent.native.action_value(data['observations'], data['actions']), rtol=1e-6)


def changed(before, after):
    """Online modules a step moved; targets lag one step as in Q-Flow and are covered by the parity test."""
    return {name for name in before if not name.startswith('modules_target_')
            and any(np.any(np.asarray(x) != np.asarray(y)) for x, y in
                   zip(jax.tree_util.tree_leaves(before[name]), jax.tree_util.tree_leaves(after[name])))}


TEACHER = {'modules_critic', 'modules_tc_critic', 'modules_actor_bc_flow'}


def test_fm_dmd_pretrains_then_freezes_the_behavior_score():
    data = batch()
    agent = FMDMDAgent.create(1, data['observations'], data['actions'], dict(SMALL, behavior_pretrain_steps=2,
                                                                              actor_interval=1))
    for step in range(4):
        before = agent.network.params
        agent, metrics = agent.update(data)
        pretraining = step < 2
        expected = TEACHER | ({'modules_behavior_score'} if pretraining else {'modules_student_score', 'modules_actor'})
        assert changed(before, agent.network.params) == expected
        assert metrics['accounting/behavior_updates'] == pretraining
        assert metrics['accounting/actor_updates'] == (not pretraining)
    config = dict(SMALL, behavior_pretrain_steps=2, lr=1e-12)
    copied = FMDMDAgent.create(1, data['observations'], data['actions'], config)
    for _ in range(3):
        copied, _ = copied.update(data)
    params = copied.network.params
    jax.tree_util.tree_map(lambda s, b: np.testing.assert_allclose(s, b, atol=1e-6),
                           params['modules_student_score'], params['modules_behavior_score'])


@pytest.mark.parametrize(('cls', 'value'), [(LocalDMDAgent, TEACHER), (PairedDMDAgent, TEACHER),
                                            (DirectQFlowDMDAgent, {'modules_value', 'modules_actor_bc_flow'})])
def test_generator_steps_every_interval_and_scores_every_update(cls, value):
    data = batch()
    agent = cls.create(2, data['observations'], data['actions'], dict(SMALL, actor_interval=2, tau=.25))
    for step in range(1, 5):
        before = agent.network.params
        agent, metrics = agent.update(data)
        active = step % 2 == 0
        assert metrics['accounting/actor_updates'] == active
        expected = value | {'modules_score_teacher', 'modules_score_student'} | ({'modules_actor'} if active else set())
        assert changed(before, agent.network.params) == expected


def test_full_teacher_targets_ignore_the_student_and_the_paired_target_uses_it():
    data = batch()
    for cls, independent in ((LocalDMDAgent, True), (PairedDMDAgent, False)):
        agent = cls.create(5, data['observations'], data['actions'], SMALL)
        other = agent.native.network.params['modules_actor']
        moved = jax.tree_util.tree_map(lambda p: p + .3, other)
        shifted = agent.replace(native=agent.native.replace(network=agent.network.replace(
            params={**agent.network.params, 'modules_actor': moved})))
        a, _ = agent.update(data)
        b, _ = shifted.update(data)
        same = all(np.array_equal(x, y) for x, y in zip(jax.tree_util.tree_leaves(a.network.params['modules_critic']),
                                                         jax.tree_util.tree_leaves(b.network.params['modules_critic'])))
        assert same == independent, cls


def test_resolved_configurations_and_validation():
    task = 'ogbench:cube-double-play-singletask-task2-v0'
    for method in ('fm_dmd', 'local_dmd', 'paired_dmd', 'direct_qflow_dmd'):
        config = resolved_configuration(method, task, base=dict(steps=50000), action_chunk_length=5)['config']
        assert config['action_chunk_port']['horizon'] == 5 and config['metadata']['candidate_count'] == 1
        assert config['agent']['discount'] == pytest.approx(.99 ** 5)
        assert config['agent']['guidance_lambda'] == 2.0 and config['agent']['q_agg'] == 'mean'   # Q-Flow's task values
        assert config['agent'].get('behavior_pretrain_steps') == (10000 if method == 'fm_dmd' else None)
    puzzle = resolved_configuration('local_dmd', 'ogbench:puzzle-4x4-play-singletask-task3-v0', base=dict(steps=10))
    assert puzzle['config']['agent']['guidance_lambda'] == 20.0 and puzzle['config']['agent']['q_agg'] == 'min'
    data = batch()
    for cls, bad in ((FMDMDAgent, dict(alpha=0.)), (FMDMDAgent, dict(behavior_pretrain_steps=-1)),
                     (LocalDMDAgent, dict(blur_sigma=0.)), (LocalDMDAgent, dict(flow_steps=1)),
                     (LocalDMDAgent, dict(regression_weight=-1.)),
                     (PairedDMDAgent, dict(actor_loss_type='bptt')), (PairedDMDAgent, dict(q_agg='max')),
                     (DirectQFlowDMDAgent, dict(actor_interval=0)), (DirectQFlowDMDAgent, dict(guidance_lambda=-1.)),
                     (DirectQFlowDMDAgent, dict(target_learning=dict(mode='crossq')))):
        with pytest.raises(ValueError):
            cls.create(0, data['observations'], data['actions'], dict(SMALL, **bad))


@pytest.mark.parametrize(('cls', 'extra'), AGENTS)
def test_deployment_uses_the_polyak_averaged_generator(cls, extra):
    data = batch()
    agent = cls.create(4, data['observations'], data['actions'],
                       dict(SMALL, actor_ema=.75, actor_interval=1, **dict(extra, behavior_pretrain_steps=0)
                            if cls is FMDMDAgent else extra))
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


@pytest.mark.parametrize(('cls', 'extra'), AGENTS)
def test_pixel_observations_train_per_network_encoders_and_resume(cls, extra):
    r = np.random.RandomState(281)
    obs = {'pixels': r.randint(0, 256, (3, 8, 8, 3), dtype=np.uint8), 'state': r.normal(size=(3, 2)).astype('f')}
    nxt = {'pixels': r.randint(0, 256, (3, 8, 8, 3), dtype=np.uint8), 'state': r.normal(size=(3, 2)).astype('f')}
    data = dict(observations=obs, next_observations=nxt, actions=r.uniform(-1, 1, (3, 2)).astype('f'),
                rewards=np.array([0., 1., -.3], 'f'), masks=np.array([1., 0., 1.], 'f'))
    config = dict(actor_hidden_dims=(8, 8), value_hidden_dims=(8, 8), flow_steps=2, time_embed_dim=4, actor_interval=1,
                  **dict(extra, behavior_pretrain_steps=0) if cls is FMDMDAgent else extra)
    agent = cls.create(8, obs, data['actions'], config)
    assert agent.config['image_port'] == 'new_per_network_cnn'
    before = agent.network.params
    agent, metrics = agent.update(data)
    assert all(np.isfinite(np.asarray(v)).all() for v in metrics.values())
    old = dict(jax.tree_util.tree_flatten_with_path(before)[0])
    trained = {path[0].key for path, x in jax.tree_util.tree_flatten_with_path(agent.network.params)[0]
               if 'ImageEncoder' in str(path) and np.any(np.asarray(x) != np.asarray(old[path]))}
    assert {'modules_actor', 'modules_actor_bc_flow'} <= trained
    flipped = dict(obs, pixels=255 - obs['pixels'])
    assert not np.allclose(agent.sample_actions(obs, 4), agent.sample_actions(flipped, 4))
    restored = cls.from_state_dict(agent.state_dict())
    np.testing.assert_array_equal(agent.sample_actions(obs, 66), restored.sample_actions(obs, 66))


@pytest.mark.parametrize('cls', [LocalDMDAgent, PairedDMDAgent, DirectQFlowDMDAgent])
def test_score_copy_init_starts_the_student_noise_predictor_at_the_teacher_one(cls):
    data = batch()
    for copy in (False, True):
        params = cls.create(0, data['observations'], data['actions'], dict(SMALL, score_copy_init=copy)).network.params
        same = all(np.array_equal(x, y) for x, y in zip(jax.tree_util.tree_leaves(params['modules_score_teacher']),
                                                         jax.tree_util.tree_leaves(params['modules_score_student'])))
        assert same == copy


def test_local_regression_pulls_the_same_seed_student_onto_the_teacher_step():
    """E||G_{J+1}(z) - sg T_J(G_J(z))||^2 for one seed; zero weight leaves the design's surrogate alone."""
    z, obs = jnp.array([[.5]]), jnp.zeros((1, 1))
    live = .3 * .5 + .1                                    # G_1(z) of the K=2 fixture
    pair = dict(index=jnp.array([0]), noise=z, teacher=jnp.array([[live + .1]]))
    for weight in (0., 2.):
        loss, info = local_actor_loss(Fixture(), dict(CFG, regression_weight=weight), obs, pair, jnp.ones((1, 1)), None)
        assert float(info['actor/regression']) == pytest.approx(.01)
        assert float(loss) == pytest.approx(live + weight * .01)
