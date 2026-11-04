"""RQL/BDPO CNN ports train on declared pixels and exactly resume native state."""
import copy
import flax
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from doublemdp.agents.common.images import image_agent_class
from doublemdp.agents.diffusion.bdpo.agent import default_config


def pixels(random,leading):
    return {'pixels':random.randint(0,256,tuple(leading)+(8,8,3),dtype=np.uint8),
            'state':random.normal(size=tuple(leading)+(2,)).astype('f')}


def array_close(a,b):
    x,tx=jax.tree_util.tree_flatten(a);y,ty=jax.tree_util.tree_flatten(b);assert tx==ty
    for u,v in zip(x,y):
        if isinstance(u,str):assert u==v
        else:np.testing.assert_array_equal(u,v)


def encoder_changed(before,after):
    return any(np.any(np.asarray(x)!=np.asarray(y)) for (p,x),y in zip(jax.tree_util.tree_flatten_with_path(before)[0],jax.tree_util.tree_leaves(after)) if 'ImageEncoder' in str(p))


def rql_examples():
    random=np.random.RandomState(82);b=4;h=2;obs=pixels(random,(h+1,b))
    batch=dict(observations=obs,actions=random.uniform(-1,1,(h+1,b,2)).astype('f'),rewards=random.normal(size=(h+1,b)).astype('f'),masks=np.ones((h+1,b),'f'),terminals=np.zeros((h+1,b),'f'))
    cfg=dict(h=h,batch_size=b,actor_hidden_dims=(8,8),value_hidden_dims=(8,8),ensemble_ct=2,flow_steps=2)
    return batch,cfg


@pytest.mark.parametrize('method', ['rql', 'adjointer'])
def test_rql_image_losses_gradients_targets_chunk_actions_and_exact_resume(method):
    batch,cfg=rql_examples();obs={k:v[0] for k,v in batch['observations'].items()};cls=image_agent_class(method)
    agent=cls.create(5,obs,batch['actions'][0],cfg);before=copy.deepcopy(agent.network.params)
    key=jax.random.PRNGKey(21)
    loss,metrics=agent.total_loss(batch,agent.network.params,key)
    other=copy.deepcopy(batch);other['observations']['pixels']=255-other['observations']['pixels']
    other_loss=agent.total_loss(other,agent.network.params,key)[0]
    assert abs(float(loss-other_loss))>1e-7
    grad=jax.grad(lambda p:agent.total_loss(batch,p,key)[0])(agent.network.params)
    assert sum(float(np.square(x).sum()) for path,x in jax.tree_util.tree_flatten_with_path(grad)[0] if 'ImageEncoder' in str(path))>0
    agent,metrics=agent.update(batch);assert all(np.isfinite(v) for v in metrics.values())
    assert encoder_changed(before['modules_actor'],agent.network.params['modules_actor'])
    assert encoder_changed(before['modules_value'],agent.network.params['modules_value'])
    for name,rate in [('value',cfg.get('tau',.005)),('actor',1-cfg.get('ema',.999))]:
        expected=jax.jit(lambda a,b:jax.tree_util.tree_map(lambda x,y:rate*x+(1-rate)*y,a,b))(before['modules_'+name],before['modules_target_'+name])
        array_close(expected,agent.network.params['modules_target_'+name])
    restored=cls.from_state_dict(agent.state_dict())
    from doublemdp.train import serialize_agent,restore_agent
    checkpoint=serialize_agent(agent,method)
    assert checkpoint['image_port'] is True
    array_close(agent.sample_actions(obs,44),restore_agent(checkpoint,method,None).sample_actions(obs,44))
    for _ in range(2):agent,left=agent.update(batch);restored,right=restored.update(batch);array_close(left,right)
    array_close(agent.state_dict(),restored.state_dict())
    assert agent.sample_actions(obs,11).shape==(4,2,2)
    array_close(agent.sample_actions(obs,11),restored.sample_actions(obs,11))
    single={k:v[0] for k,v in obs.items()};trace=agent.sample_trace(single,22)
    np.testing.assert_array_equal(trace['final_actions'][0],agent.sample_actions(single,22))
    assert agent.state_dict()['image_port'] is True
    with pytest.raises(ValueError):agent.sample_actions(dict(single,simulator_state=np.zeros(2)),2)


def test_bdpo_image_pretraining_handoff_rl_encoder_updates_trace_and_resume():
    random=np.random.RandomState(91);b=4;obs=pixels(random,(b,));nxt=pixels(random,(b,))
    batch=dict(observations=obs,next_observations=nxt,actions=random.uniform(-1,1,(b,2)).astype('f'),rewards=random.normal(size=b).astype('f'),masks=np.zeros(b,'f'))
    cfg=default_config('smoke');cfg.update(pretrain_steps=2,warmup_steps=0,batch_size=b,eval_num_samples=2,temperature=0.)
    cfg['diffusion'].update(steps=2,mlp_hidden_dims=(8,8),time_dim=4)
    cfg['critic'].update(hidden_dims=(8,8),ensemble_size=2,num_samples=1,update_ratio=1,q_target='mean',rho=0.)
    cls=image_agent_class('bdpo');agent=cls.create(4,obs,batch['actions'],cfg)
    before=copy.deepcopy(agent.behavior.params)
    # Same initial state and RNG, changed pixels must change learned gradients.
    altered=cls.from_state_dict(agent.state_dict());changed=copy.deepcopy(batch);changed['observations']['pixels']=255-obs['pixels']
    agent,info=agent.update(batch);altered,other=altered.update(changed)
    assert abs(float(info['ddpm_loss']-other['ddpm_loss']))>1e-7
    assert encoder_changed(before,agent.behavior.params)
    restored=cls.from_state_dict(agent.state_dict())
    from doublemdp.train import serialize_agent,restore_agent
    checkpoint=serialize_agent(agent,'bdpo')
    assert checkpoint['image_port'] is True
    array_close(agent.sample_actions(obs,44),restore_agent(checkpoint,'bdpo',None).sample_actions(obs,44))
    # Cross the BC->RL handoff on both runs and preserve all native schedules.
    for _ in range(4):
        agent,left=agent.update(batch);restored,right=restored.update(batch)
        array_close(left,right);assert all(np.all(np.isfinite(v)) for v in left.values())
    array_close(agent.state_dict(),restored.state_dict())
    assert not agent._is_pretraining and agent._n_pretraining_steps==2 and agent._n_training_steps==3
    assert agent.sample_actions(obs,18).shape==(b,2)
    array_close(agent.sample_actions(obs,18),restored.sample_actions(obs,18))
    trace=agent.sample_trace(obs,seed=18,num_samples=2)
    # Instrumented versus fused sampler calls may differ by float32 rounding;
    # checkpoint continuation above remains bit-exact.
    np.testing.assert_allclose(trace['actions'],agent.sample_actions(obs,18,num_samples=2),atol=1e-5,rtol=2e-6)
    with pytest.raises(ValueError):agent.sample_actions(dict(obs,privileged_state=np.zeros((b,2))),18)
