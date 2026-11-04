import jax
import jax.numpy as jnp
import numpy as np
from doublemdp.agents.simple.bc.agent import BCAgent
from tests.helpers.native_sources import iql_source,tree_close,batch


def test_gaussian_bc_likelihood_gradient_adam_and_offline_isolation():
    src=iql_source();b=batch();agent=BCAgent.create(3,b['observations'],b['actions'],dict(hidden_dims=[16,16],max_steps=20))
    # Independent source Gaussian actor applied to identical parameters/noise.
    net=src.policy.NormalTanhPolicy((16,16),2,log_std_scale=1e-3,log_std_min=-5.,state_dependent_std=False,tanh_squash_distribution=False)
    old=agent.actor
    reference=src.Model(step=old.step,apply_fn=net,params=old.params,tx=old.tx,opt_state=old.opt_state)
    @jax.jit
    def source_update(rng,actor,observations,actions):
        # Author IQL trains inside one jitted update. An eager GPU reference
        # changes dot/fusion precision and is not that execution boundary.
        rng,key=jax.random.split(rng)
        def source_loss(params):
            loss=-actor.apply({'params':params},observations,training=True,rngs={'dropout':key}).log_prob(actions).mean()
            return loss,{'actor_loss':loss}
        actor,info=actor.apply_gradient(source_loss)
        return rng,actor,info
    rng,reference,expected_info=source_update(agent.rng,reference,b['observations'],b['actions'])
    # Reward field deliberately unusable: BC must never read it.
    b['rewards']=lambda: (_ for _ in ()).throw(AssertionError('oracle'))
    _,info=agent.update(b);tree_close(agent.actor.params,reference.params);tree_close(agent.actor.opt_state,reference.opt_state)
    tree_close(agent.rng,rng)
    np.testing.assert_allclose(info['actor_loss'],expected_info['actor_loss'],rtol=2e-6)
    restored=BCAgent.from_state_dict(agent.state_dict());agent.update(b);restored.update(b)
    tree_close(agent.state_dict(),restored.state_dict())
    before=np.asarray(agent.rng).copy()
    for temperature in (0.,.7):
        _,expected=src.policy.sample_actions(jax.random.PRNGKey(19),net,agent.actor.params,b['observations'],temperature)
        actual=agent.sample_actions(b['observations'],seed=19,temperature=temperature)
        np.testing.assert_array_equal(actual,np.clip(np.asarray(expected),-1,1))
        np.testing.assert_array_equal(agent.sample_actions(b['observations'],seed=19,temperature=temperature),actual)
    np.testing.assert_array_equal(agent.rng,before)
