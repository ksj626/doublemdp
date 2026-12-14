"""FIN's reverse critic chain, bootstrap, local gradients, and saved state."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from doublemdp.agents.flow.fin.agent import FINAgent
from doublemdp.agents.flow.fin.native import FINAgent as NativeFIN
from doublemdp.registry import method_spec
from tests.agents.test_flow_parity import tree_close


def example(horizon=1, action_dim=2, images=False):
    rng = np.random.RandomState(91)
    obs = rng.normal(size=(4, 3)).astype('f')
    nxt = rng.normal(size=(4, horizon, 3)).astype('f')
    if images:
        obs = dict(pixels=rng.randint(0, 256, (4, 8, 8, 3), dtype=np.uint8), state=obs)
        nxt = dict(pixels=rng.randint(0, 256, (4, horizon, 8, 8, 3), dtype=np.uint8), state=nxt)
    data = dict(observations=obs, next_observations=nxt,
                actions=np.tanh(rng.normal(size=(4, horizon, action_dim))).astype('f'),
                rewards=rng.normal(size=(4, horizon)).astype('f'),
                masks=np.ones((4, horizon), dtype='f'), valid=np.ones((4, horizon), dtype='f'))
    data['masks'][0, -1] = 0
    cfg = dict(actor_hidden_dims=(8,), value_hidden_dims=(8,), flow_steps=2,
               num_qs=2, horizon_length=horizon, action_chunking=horizon > 1,
               best_of_n=1, alpha=2., batch_size=4)
    return data, cfg


def test_config_inherits_fbrac_except_fin_defaults_and_identifies_custom_method():
    fin, base = method_spec('fin'), method_spec('fbrac')
    assert fin['metadata']['source_commit'] is None
    assert fin['metadata']['base_method'] == 'fbrac'
    actual = dict(fin['agent'])
    assert actual.pop('bootstrap_chain') == 'sde'
    assert actual['alpha'] == 1.0
    actual['alpha'] = base['agent']['alpha']
    actual['agent_name'] = 'fbrac'
    assert actual == base['agent']
    assert set(fin['task_overrides']) == set(base['task_overrides'])
    for task, record in fin['task_overrides'].items():
        actual = dict(record['agent'])
        expected = dict(base['task_overrides'][task]['agent'])
        assert actual['alpha'] == method_spec('rql')['task_overrides'][task]['agent']['alpha']
        actual['alpha'] = expected['alpha']
        actual.pop('agent_name', None)
        expected.pop('agent_name', None)
        assert actual == expected


@pytest.mark.parametrize('horizon', [1, 5])
def test_current_critic_input_reverses_dataset_actions_and_targets_are_detached(horizon):
    data, cfg = example(horizon)
    agent = FINAgent.create(4, data['observations'], data['actions'][:, 0], cfg)
    batch = agent.prepare_batch(data)
    key = jax.random.PRNGKey(85)
    current, future, reward, discount, valid = agent.native.td_inputs(batch, key)
    current_key, future_key = jax.random.split(key)
    t = jax.random.uniform(current_key, (4, 1))
    # RQL integrates backward from each logged action, using F equal steps
    # over that row's remaining interval, rather than forward interpolation.
    x = batch['actions'].reshape(4, -1)
    f = jnp.ones_like(t)
    dt = (1-t)/cfg['flow_steps']
    for _ in range(cfg['flow_steps']):
        x = x-dt*agent.network.select('actor_flow')(batch['observations'], x, f)
        f = f-dt
    np.testing.assert_allclose(current[1], x, rtol=2e-6, atol=2e-6)
    np.testing.assert_array_equal(current[0], batch['observations'])
    np.testing.assert_array_equal(current[2], t)
    tree_close(future, agent.native.bootstrap_inputs(batch['next_observations'][:, -1], future_key), 0, 0)
    next_time_key = jax.random.split(future_key, 3)[0]
    np.testing.assert_array_equal(future[2], jax.random.randint(next_time_key, (4, 1), 0, 2)/2)
    np.testing.assert_array_equal(future[0], batch['next_observations'][:, -1])
    assert not np.allclose(current[2], future[2])
    next_qs = agent.network.select('target_critic')(*future)
    target = reward+discount*(next_qs.mean(0)-agent.config['rho']*next_qs.std(0))
    q = agent.network.select('critic')(*current)
    loss, _ = agent.native.critic_loss(batch, agent.network.params, key)
    np.testing.assert_allclose(loss, ((q-target)**2*valid).mean(), rtol=2e-6)

    # Bind all network weights to the traced tree: critic differentiation must
    # stop through the reverse actor chain as well as the successor target.
    def critic_loss(params):
        native = agent.native.replace(network=agent.network.replace(params=params))
        return native.critic_loss(batch, params, key)[0]
    grads = jax.grad(critic_loss)(agent.network.params)
    for name in ('modules_actor_flow', 'modules_target_critic'):
        assert all(np.count_nonzero(v) == 0 for v in jax.tree_util.tree_leaves(grads[name]))
    assert any(np.count_nonzero(v) for v in jax.tree_util.tree_leaves(grads['modules_critic']))
    actor_grads = jax.grad(lambda p: agent.native.actor_loss(batch, p, key)[0])(agent.network.params)
    assert any(np.count_nonzero(v) for v in jax.tree_util.tree_leaves(actor_grads['modules_actor_flow']))
    for name in ('modules_critic', 'modules_target_critic'):
        assert all(np.count_nonzero(v) == 0 for v in jax.tree_util.tree_leaves(actor_grads[name]))


@pytest.mark.parametrize('chain', ['ode', 'sde'])
@pytest.mark.parametrize('candidates', [1, 3])
def test_next_latent_is_actual_current_policy_prefix_with_consistent_candidate_selection(chain, candidates):
    observations = jnp.arange(12, dtype=jnp.float32).reshape(4, 3)/10
    class Network:
        def select(self, name):
            if name == 'actor_flow':
                return lambda obs, x, t: jnp.broadcast_to(.1+obs[..., :1], x.shape)
            assert name == 'critic'  # Selection uses online endpoint values.
            return lambda obs, actions: jnp.stack([actions[..., 0], actions[..., 0]])
    fake = SimpleNamespace(config=dict(flow_steps=2, action_dim=2, horizon_length=1,
        action_chunking=False, bootstrap_chain=chain, best_of_n=candidates), network=Network())
    key = jax.random.PRNGKey(19)
    actual_obs, actual, times = NativeFIN.bootstrap_inputs(fake, observations, key)
    time_key, noise_key, path_key = jax.random.split(key, 3)
    stops = jax.random.randint(time_key, (4, 1), 0, 2)
    shape = (4, 2) if candidates == 1 else (4, candidates, 2)
    noise = jax.random.normal(noise_key, shape)
    velocity = .1+observations[:, :1]
    if candidates > 1:
        velocity = velocity[:, None]
    first = noise+.5*velocity if chain == 'ode' else velocity+jnp.sqrt(3.)*jax.random.normal(jax.random.fold_in(path_key, 0), shape)
    prefixes = jnp.where((stops if candidates == 1 else stops[:, None]) == 0, noise, first)
    if candidates > 1:
        endpoints = first+.5*velocity  # The final SDE interval is ODE.
        chosen = jnp.argmax(jnp.clip(endpoints, -1, 1)[..., 0], axis=-1)
        prefixes = prefixes[jnp.arange(4), chosen]
    np.testing.assert_array_equal(actual_obs, observations)
    np.testing.assert_allclose(actual, prefixes, rtol=2e-6, atol=2e-6)
    np.testing.assert_array_equal(times, stops/2)


def test_actor_gradient_is_one_local_step_with_fbrac_loss_scaling():
    noisy = jnp.array([[.2, -.3], [.7, .1], [-.4, .5], [.2, .1]])
    time = jnp.array([[.2], [.9], [.1], [.8]])
    target = jnp.array([[.8, -.2], [.1, -.5], [.3, .2], [-.5, .1]])
    valid = jnp.array([1., 1., 0., 1.])
    class Network:
        def select(self, name):
            if name == 'actor_flow':
                return lambda obs, x, t, params: params['theta']*x
            assert name == 'critic'
            def value(obs, x, t):
                base = jnp.square(x).sum(-1)+.3*t[..., 0]
                return jnp.stack([base, 2*base])
            return value
    fake = SimpleNamespace(config=dict(flow_steps=2, alpha=3.), network=Network(),
        data_actions=lambda b: b['actions'][:, 0],
        forward_noising=lambda a, rng: (noisy, time, target))
    batch = dict(observations=jnp.zeros((4, 3)), actions=jnp.zeros((4, 1, 2)), valid=valid[:, None])
    theta = .4
    delta = jnp.minimum(.5, 1-time)
    local = noisy+delta*theta*noisy
    expected_bc = (jnp.square(theta*noisy-target).mean(-1)*valid).mean()
    expected_q = (1.5*(jnp.square(local).sum(-1)+.3*(time+delta)[..., 0])*valid).mean()
    actual, info = NativeFIN.actor_loss(fake, batch, {'theta': theta}, jax.random.PRNGKey(0))
    np.testing.assert_allclose(actual, expected_bc-expected_q/3, rtol=2e-6)
    expected_grad = (2*((theta*noisy-target)*noisy).mean(-1)*valid).mean()
    expected_grad -= (3*(local*delta*noisy).sum(-1)*valid).mean()/3
    actual_grad = jax.grad(lambda w: NativeFIN.actor_loss(fake, batch, {'theta': w}, jax.random.PRNGKey(0))[0])(theta)
    np.testing.assert_allclose(actual_grad, expected_grad, rtol=2e-6, atol=2e-6)


@pytest.mark.parametrize('mode', ['native', 'online', 'self_regularized', 'functional_regularized', 'crossq'])
def test_target_modes_update_and_resume_inner_value_state(mode):
    data, cfg = example()
    cfg['target_learning'] = dict(mode=mode, self_regularized_steps=2, reference_period=2, normalization_warmup=0)
    agent = FINAgent.create(7, data['observations'], data['actions'][:, 0], cfg)
    agent, metrics = agent.update(data)
    assert all(np.all(np.isfinite(v)) for v in metrics.values())
    if mode == 'self_regularized':
        assert int(metrics['target_learning/critic_steps']) == 2
        assert float(metrics['critic/regularization']) > 0
    restored = FINAgent.from_state_dict(agent.state_dict())
    obs, key = data['observations'][0], jax.random.PRNGKey(44)
    tree_close(agent.sample_actions(obs, key), restored.sample_actions(obs, key), 0, 0)
    agent, metrics = agent.update(data)
    restored, other = restored.update(data)
    tree_close(metrics, other, 0, 0)
    tree_close(agent.state_dict(), restored.state_dict(), 0, 0)


@pytest.mark.parametrize('mode', ['online', 'functional_regularized'])
def test_first_variant_update_keeps_fin_inner_inputs_and_local_actor(mode):
    # Initially target and current critics are equal and the FR penalty is
    # zero. The first updates must therefore agree, even though one path uses
    # the generic target learner. This catches accidental endpoint-FBRAC TD.
    data, cfg = example()
    native = FINAgent.create(16, data['observations'], data['actions'][:, 0], cfg)
    variant = FINAgent.create(16, data['observations'], data['actions'][:, 0],
                             dict(cfg, target_learning={'mode': mode}))
    native, _ = native.update(data)
    variant, _ = variant.update(data)
    for key in ('modules_actor_flow', 'modules_critic'):
        tree_close(native.network.params[key], variant.network.params[key])


@pytest.mark.parametrize('images,mode', [(False, 'crossq'), (True, 'native')])
def test_h5_image_and_state_traces_use_the_endpoint_and_resume(images, mode):
    data, cfg = example(5, images=images)
    cfg.update(best_of_n=2, target_learning=dict(mode=mode, normalization_warmup=0))
    agent = FINAgent.create(8, data['observations'], data['actions'][:, 0], cfg)
    agent, metrics = agent.update(data)
    assert all(np.all(np.isfinite(v)) for v in metrics.values())
    obs = jax.tree_util.tree_map(lambda x: x[0], data['observations'])
    key = jax.random.PRNGKey(22)
    trace = agent.sample_trace(obs, key)
    deployed = agent.sample_actions(obs, key)
    # The trace evaluates CNN passes outside the fused deployment JIT; allow
    # normal float32 fusion roundoff while requiring the same selected action.
    tree_close(trace['actions'], deployed)
    assert trace['actions'].shape == (5, 2)
    packed = jnp.asarray(agent.prepare_observations(obs))
    packed = jnp.broadcast_to(packed, (2, packed.shape[-1]))
    endpoint = agent.network.select('critic')(packed, trace['candidate_actions'], jnp.ones((2, 1))).mean(0)
    tree_close(trace['candidate_q'], endpoint, 0, 0)
    restored = FINAgent.from_state_dict(agent.state_dict())
    tree_close(restored.sample_actions(obs, key), deployed, 0, 0)
    updated, m1 = agent.update(data)
    resumed, m2 = restored.update(data)
    tree_close(m1, m2, 0, 0)
    tree_close(updated.state_dict(), resumed.state_dict(), 0, 0)


def test_scalar_actions_retain_the_vector_axis():
    data, cfg = example(action_dim=1)
    agent = FINAgent.create(8, data['observations'], data['actions'][:, 0], cfg)
    agent, metrics = agent.update(data)
    assert all(np.all(np.isfinite(v)) for v in metrics.values())
    assert agent.sample_actions(data['observations'], 42).shape == (4, 1)
