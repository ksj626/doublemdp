import jax
import jax.numpy as jnp
import numpy as np
import pytest
from doublemdp.agents.simple.rebrac import ReBRACAgent
from test_simple_diffusion_sources import rebrac_source,tree_close,batch


def test_native_rebrac_update_order_old_actor_ema_and_delayed_updates():
    src=rebrac_source();b=batch();agent=ReBRACAgent.create(7,b['observations'],b['actions'],dict(hidden_dim=16))
    nb=dict(states=jnp.asarray(b['observations']),actions=jnp.asarray(b['actions']),next_states=jnp.asarray(b['next_observations']),next_actions=jnp.asarray(b['next_actions']),rewards=jnp.asarray(b['rewards']),dones=1-jnp.asarray(b['masks']))
    actor,critic,rng=agent.actor,agent.critic,agent.rng
    metrics=src.Metrics.create(['critic_loss','q_min','actor_loss','bc_mse_policy','bc_mse_random','action_mse'])
    cfg=agent.config
    rng,actor,critic,metrics=src.update_td3(rng,actor,critic,nb,metrics,**{k:cfg[k] for k in ('gamma','actor_bc_coef','critic_bc_coef','tau','policy_noise','noise_clip','normalize_q')})
    old_target=agent.actor.params
    agent.update(b);tree_close(agent.actor.params,actor.params);tree_close(agent.critic.params,critic.params)
    tree_close(agent.actor.opt_state,actor.opt_state);tree_close(agent.critic.opt_state,critic.opt_state)
    tree_close(agent.actor.target_params,old_target) # source actor EMA uses pre-update actor
    tree_close(agent.rng,rng)
    restored=ReBRACAgent.from_state_dict(agent.state_dict());before=agent.actor.params
    agent.update(b);restored.update(b);tree_close(agent.state_dict(),restored.state_dict());tree_close(agent.actor.params,before)
    assert agent.counters['actor_updates']==1 and agent.counters['critic_updates']==2
    bad={**b,'next_action_valid':np.zeros(5)}
    with pytest.raises(ValueError,match='valid recorded'):agent.update(bad)
    with pytest.raises(ValueError,match='recorded next_actions'):agent.update({k:v for k,v in b.items() if k!='next_actions'})
