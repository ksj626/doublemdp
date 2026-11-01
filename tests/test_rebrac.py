import jax
import jax.numpy as jnp
import numpy as np
import pytest
from functools import partial
from doublemdp.agents.simple.rebrac import ReBRACAgent
from test_simple_diffusion_sources import rebrac_source,tree_close,batch


def test_native_rebrac_update_order_old_actor_ema_and_delayed_updates():
    src=rebrac_source();b=batch();agent=ReBRACAgent.create(7,b['observations'],b['actions'],dict(hidden_dim=16))
    nb=dict(states=jnp.asarray(b['observations']),actions=jnp.asarray(b['actions']),next_states=jnp.asarray(b['next_observations']),next_actions=jnp.asarray(b['next_actions']),rewards=jnp.asarray(b['rewards']),dones=1-jnp.asarray(b['masks']))
    cfg=agent.config
    # Use the independent upstream networks with the same fixed parameters.
    actor=agent.actor.replace(apply_fn=src.DetActor(2,cfg['hidden_dim'],cfg['actor_ln'],cfg['actor_n_hiddens']).apply)
    critic=agent.critic.replace(apply_fn=src.EnsembleCritic(cfg['hidden_dim'],2,cfg['critic_ln'],cfg['critic_n_hiddens']).apply)
    @partial(jax.jit,static_argnames=('full',))
    def reference_update(rng,actor,critic,data,*,full):
        # The original launcher compiles its entire fori_loop update. Eager
        # source calls have different GPU dot/fusion rounding boundaries.
        metrics=src.Metrics.create(['critic_loss','q_min','actor_loss','bc_mse_policy','bc_mse_random','action_mse'])
        params={k:cfg[k] for k in ('gamma','actor_bc_coef','critic_bc_coef','tau','policy_noise','noise_clip')}
        if full:result=src.update_td3(rng,actor,critic,data,metrics,normalize_q=cfg['normalize_q'],**params)
        else:result=src.update_td3_no_targets(rng,actor,critic,data,metrics=metrics,**params)
        rng,actor,critic,metrics=result
        return rng,actor,critic,{k:v[0]/jnp.maximum(v[1],1) for k,v in metrics.accumulators.items()}
    rng,actor,critic,info=reference_update(agent.rng,actor,critic,nb,full=True)
    old_target=agent.actor.params
    _,actual=agent.update(b);tree_close(agent.actor.params,actor.params);tree_close(agent.critic.params,critic.params)
    for key,value in actual.items():np.testing.assert_allclose(value,np.asarray(info[key]).mean(),atol=2e-6,rtol=2e-5)
    tree_close(agent.actor.opt_state,actor.opt_state);tree_close(agent.critic.opt_state,critic.opt_state)
    tree_close(agent.actor.target_params,old_target) # source actor EMA uses pre-update actor
    tree_close(agent.rng,rng)
    restored=ReBRACAgent.from_state_dict(agent.state_dict());before=agent.actor.params
    rng,actor,critic,info=reference_update(rng,actor,critic,nb,full=False)
    _,actual=agent.update(b);restored.update(b);tree_close(agent.state_dict(),restored.state_dict());tree_close(agent.actor.params,before)
    for key,value in actual.items():np.testing.assert_allclose(value,np.asarray(info[key]).mean(),atol=2e-6,rtol=2e-5)
    tree_close(agent.actor.opt_state,actor.opt_state);tree_close(agent.critic.opt_state,critic.opt_state)
    tree_close(agent.critic.params,critic.params);tree_close(agent.rng,rng)
    assert agent.counters['actor_updates']==1 and agent.counters['critic_updates']==2
    bad={**b,'next_action_valid':np.zeros(5)}
    with pytest.raises(ValueError,match='valid recorded'):agent.update(bad)
    with pytest.raises(ValueError,match='recorded next_actions'):agent.update({k:v for k,v in b.items() if k!='next_actions'})
