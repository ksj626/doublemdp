"""Independent post-warmup check of the released CrossQ BRN equations."""
import numpy as np
import pytest


def source_formula(x, running_mean, running_var, epsilon=.001):
    mean = x.mean(0)
    variance = np.maximum(np.square(x).mean(0) - np.square(mean), 0)
    r = np.clip(np.sqrt(variance + epsilon) / np.sqrt(running_var + epsilon), 1/3, 3)
    d = np.clip((mean - running_mean) / np.sqrt(running_var + epsilon), -5, 5)
    corrected_mean = mean - d * np.sqrt(variance) / r
    corrected_var = variance / np.square(r)
    return (x - corrected_mean) / np.sqrt(corrected_var + epsilon)


@pytest.mark.parametrize('backend', ['jax', 'torch'])
def test_postwarmup_matches_source_low_variance_and_checkpointed_inference(backend):
    # Constant and near-constant features distinguish source moment correction
    # from textbook BRN, which places epsilon before multiplying by r.
    x = np.array([[1, .001, 10, 0], [1, .0011, -10, .001],
                  [1, .0009, 10, -.001], [1, .0012, -10, .002]], dtype=np.float32)
    expected = source_formula(x, np.zeros(4, np.float32), np.ones(4, np.float32))
    if backend == 'jax':
        jax = pytest.importorskip('jax')
        import jax.numpy as jnp
        import flax.serialization
        from doublemdp.agents.common.target_jax import BatchRenorm
        model = BatchRenorm(warmup=0)
        variables = model.init(jax.random.PRNGKey(1), jnp.asarray(x))
        output, changed = model.apply(variables, x, training=True, mutable=['batch_stats'])
        np.testing.assert_allclose(output, expected, rtol=2e-5, atol=2e-6)
        grad = jax.grad(lambda inputs: jnp.square(model.apply(variables, inputs,
            training=True, mutable=['batch_stats'])[0]).sum())(jnp.asarray(x))
        assert np.isfinite(grad).all()
        variables = dict(variables, batch_stats=changed['batch_stats'])
        assert int(variables['batch_stats']['count']) == 1
        saved = flax.serialization.to_bytes(variables)
        inference = model.apply(variables, x)
        assert flax.serialization.to_bytes(variables) == saved
        restored = flax.serialization.from_bytes(variables, saved)
        np.testing.assert_array_equal(model.apply(restored, x), inference)
        resumed, state = model.apply(restored, x, training=True, mutable=['batch_stats'])
        np.testing.assert_allclose(resumed, source_formula(x, np.asarray(variables['batch_stats']['mean']),
            np.asarray(variables['batch_stats']['var'])), rtol=2e-5, atol=2e-6)
        assert int(state['batch_stats']['count']) == 2
    else:
        torch = pytest.importorskip('torch')
        from copy import deepcopy
        from doublemdp.agents.common.target_learning import options
        from doublemdp.agents.diffusion.diffusion_ql.targets import BatchRenorm
        cfg = options({'target_learning': {'mode': 'crossq', 'normalization_warmup': 0}})
        model = BatchRenorm(4, cfg)
        inputs = torch.tensor(x, requires_grad=True)
        output = model(inputs)
        np.testing.assert_allclose(output.detach(), expected, rtol=2e-5, atol=2e-6)
        output.square().sum().backward()
        assert torch.isfinite(inputs.grad).all()
        assert int(model.steps) == 1
        saved = deepcopy(model.state_dict())
        model.eval()
        inference = model(torch.tensor(x))
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, saved[name], rtol=0, atol=0)
        restored = BatchRenorm(4, cfg)
        restored.load_state_dict(saved)
        restored.eval()
        torch.testing.assert_close(restored(torch.tensor(x)), inference, rtol=0, atol=0)
        restored.train()
        resumed = restored(torch.tensor(x))
        np.testing.assert_allclose(resumed.detach(), source_formula(x, saved['running_mean'].numpy(),
            saved['running_var'].numpy()), rtol=2e-5, atol=2e-6)
        assert int(restored.steps) == 2
