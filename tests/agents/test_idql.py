import jax
import numpy as np
from doublemdp.agents.diffusion.idql.agent import IDQLAgent,ArraySpace
from doublemdp.agents.simple._adapter import numeric_batch
from tests.helpers.native_sources import idql_source,tree_close,batch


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


def test_paper_separate_batches_source_actor_critic_optimizer_parity_and_resume():
    src=idql_source();base=batch();actor={key:np.repeat(value,2,axis=0) for key,value in base.items()};critic={key:value[:3] for key,value in base.items()}
    cfg=dict(critic_hidden_dims=[16,16],actor_num_blocks=1,time_dim=8,N=2,decay_steps=30,training_schedule='paper_separate_2_to_1',paper_actor_batch_size=len(actor['actions']),paper_critic_batch_size=3)
    agent=IDQLAgent.create(5,base['observations'],base['actions'],cfg)
    native={key:value for key,value in agent.config.items() if key not in ('training_schedule','paper_actor_batch_size','paper_critic_batch_size')}
    ref=src.DDPMIQLLearner.create(5,ArraySpace(base['observations'][0]),ArraySpace(base['actions'][0]),**native)
    for step in range(4):
        ref,expected=ref.actor_update(numeric_batch(actor))
        if step%2:
            ref,extra=ref.critic_update(numeric_batch(critic));expected.update(extra)
        _,actual=agent.update(dict(actor=actor,critic=critic if step%2 else None))
        for key,value in expected.items():np.testing.assert_allclose(actual[key],value,rtol=2e-5,atol=2e-6)
        for name in agent.model_names:
            tree_close(getattr(agent.native,name).params,getattr(ref,name).params)
            tree_close(getattr(agent.native,name).opt_state,getattr(ref,name).opt_state)
        if step==0:agent=IDQLAgent.from_state_dict(agent.state_dict())
    assert agent.counters['actor_updates']==4 and agent.counters['critic_updates']==2 and agent.counters['value_updates']==2
    assert agent.counters['sampled_transitions']==4*len(actor['actions'])+6
    tree_close(agent.native.rng,ref.rng)
