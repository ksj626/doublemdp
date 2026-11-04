import jax
import numpy as np
from doublemdp.agents.simple.iql.agent import IQLAgent
from doublemdp.agents.simple._adapter import numeric_batch
from tests.helpers.native_sources import iql_source,tree_close,batch


def test_original_iql_losses_gradients_optimizer_sampler_and_resume():
    src=iql_source();b=batch();cfg=dict(hidden_dims=[16,16],dropout_rate=.1,max_steps=30)
    agent=IQLAgent.create(42,b['observations'],b['actions'],cfg)
    ref=src.Learner(42,b['observations'][:1],b['actions'][:1],**agent.config)
    for n in agent.model_names:tree_close(getattr(agent.native,n).params,getattr(ref,n).params)
    # Adam moments encode actual first/second gradient moments; compare complete states.
    expected=ref.update(src.Batch(**numeric_batch(b)));agent,actual=agent.update(b)
    for k,v in expected.items():np.testing.assert_allclose(actual[k],np.asarray(v).mean(),rtol=2e-5,atol=2e-6)
    for n in agent.model_names:
        x,y=getattr(agent.native,n),getattr(ref,n);tree_close(x.params,y.params);tree_close(x.opt_state,y.opt_state)
    key=jax.random.PRNGKey(19);rng,acts=src.policy.sample_actions(key,ref.actor.apply_fn,ref.actor.params,b['observations'],.7)
    np.testing.assert_allclose(agent.sample_actions(b['observations'],seed=19,temperature=.7),np.clip(acts,-1,1),atol=2e-6)
    restored=IQLAgent.from_state_dict(agent.state_dict());agent.update(b);restored.update(b)
    tree_close(agent.state_dict(),restored.state_dict())
