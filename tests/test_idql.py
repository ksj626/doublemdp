import jax
import numpy as np
from doublemdp.agents.diffusion.idql import IDQLAgent,ArraySpace
from doublemdp.agents.simple._adapter import numeric_batch
from test_simple_diffusion_sources import idql_source,tree_close,batch


def test_corrected_offline_idql_source_loss_gradient_optimizer_sampler_resume():
    src=idql_source();b=batch();cfg=dict(critic_hidden_dims=[16,16],actor_num_blocks=1,time_dim=8,N=2,decay_steps=30)
    agent=IDQLAgent.create(5,b['observations'],b['actions'],cfg)
    ref=src.DDPMIQLLearner.create(5,ArraySpace(b['observations'][0]),ArraySpace(b['actions'][0]),**agent.config)
    for n in agent.model_names:tree_close(getattr(agent.native,n).params,getattr(ref,n).params)
    ref,expected=ref.update(numeric_batch(b));actual=agent.update(b)[1]
    for k,v in expected.items():np.testing.assert_allclose(actual[k],v,rtol=2e-5,atol=2e-6)
    for n in agent.model_names:
        tree_close(getattr(agent.native,n).params,getattr(ref,n).params)
        tree_close(getattr(agent.native,n).opt_state,getattr(ref,n).opt_state)
    ref=ref.replace(rng=jax.random.PRNGKey(13));actions=[]
    for obs in b['observations']:
        a,ref=ref.eval_actions(obs);actions.append(a)
    np.testing.assert_allclose(agent.sample_actions(b['observations'],seed=13),actions,rtol=2e-5,atol=2e-6)
    restored=IDQLAgent.from_state_dict(agent.state_dict());agent.update(b);restored.update(b)
    tree_close(agent.state_dict(),restored.state_dict())
