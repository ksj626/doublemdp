import jax
import jax.numpy as jnp
import numpy as np
from doublemdp.agents.simple.bc import BCAgent
from test_simple_diffusion_sources import iql_source,tree_close,batch


def test_gaussian_bc_likelihood_gradient_adam_and_offline_isolation():
    src=iql_source();b=batch();agent=BCAgent.create(3,b['observations'],b['actions'],dict(hidden_dims=[16,16],max_steps=20))
    # Independent source Gaussian actor applied to identical parameters/noise.
    net=src.policy.NormalTanhPolicy((16,16),2,log_std_scale=1e-3,log_std_min=-5.,state_dependent_std=False,tanh_squash_distribution=False)
    old=agent.actor; rng,key=jax.random.split(agent.rng)
    def source_loss(params):return -net.apply({'params':params},b['observations'],training=True,rngs={'dropout':key}).log_prob(b['actions']).mean()
    loss,grad=jax.value_and_grad(source_loss)(old.params)
    updates,state=old.tx.update(grad,old.opt_state,old.params)
    import optax
    expected=optax.apply_updates(old.params,updates)
    # Reward field deliberately unusable: BC must never read it.
    b['rewards']=lambda: (_ for _ in ()).throw(AssertionError('oracle'))
    _,info=agent.update(b);tree_close(agent.actor.params,expected);tree_close(agent.actor.opt_state,state)
    np.testing.assert_allclose(info['actor_loss'],loss,rtol=2e-6)
    restored=BCAgent.from_state_dict(agent.state_dict());agent.update(b);restored.update(b)
    tree_close(agent.state_dict(),restored.state_dict())
