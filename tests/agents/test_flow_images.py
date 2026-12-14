"""New CNN ports: pixel dependence, trained encoders, native targets, resume."""
import copy
import flax
import jax
import numpy as np
import pytest
from doublemdp.agents.flow import adapters

CLASSES=[adapters.FQLAgent,adapters.FBRACAgent,adapters.IFQLAgent,adapters.QAMAgent,adapters.QSMOfflineAgent,adapters.QFlowAgent,adapters.QFlowAdvancedAgent]

def close(a,b):
    x,tx=jax.tree_util.tree_flatten(a);y,ty=jax.tree_util.tree_flatten(b);assert tx==ty
    for u,v in zip(x,y):np.testing.assert_allclose(u,v,atol=0,rtol=0)

@pytest.mark.parametrize('cls',CLASSES)
def test_new_cnn_port_trains_on_pixels_preserves_targets_and_resumes(cls):
    r=np.random.RandomState(281);b=3
    obs={'pixels':r.randint(0,256,(b,8,8,3),dtype=np.uint8),'state':r.normal(size=(b,2)).astype('f')}
    nxt={'pixels':r.randint(0,256,(b,8,8,3),dtype=np.uint8),'state':r.normal(size=(b,2)).astype('f')}
    actions=r.uniform(-1,1,(b,2)).astype('f')
    cfg=dict(actor_hidden_dims=(8,8),value_hidden_dims=(8,8),flow_steps=2,diffusion_steps=2,time_dim=4,num_qs=2,num_ensembles=2,num_samples=2,best_of_n=1,use_time_embed=True,time_embed_dim=4,horizon_length=1)
    if cls==adapters.QSMOfflineAgent:cfg.update(alpha=3.,inv_temp=2.)
    agent=cls.create(8,obs,actions,cfg)
    assert agent.config['image_port']=='new_per_network_cnn'
    batch=dict(observations=obs,next_observations=nxt,actions=actions,rewards=np.array([0.,1.,-.3],dtype='f'),masks=np.array([1.,0.,1.],dtype='f'))
    before=copy.deepcopy(agent.network.params)
    native_batch=agent.prepare_batch(batch);key=jax.random.PRNGKey(31)
    grads=jax.grad(lambda p:agent.native.total_loss(native_batch,p,key)[0])(agent.network.params)
    encoder_gradients=[x for path,x in jax.tree_util.tree_flatten_with_path(grads)[0] if 'ImageEncoder' in str(path) and 'modules_target_' not in str(path)]
    assert encoder_gradients and sum(float(np.square(x).sum()) for x in encoder_gradients)>0
    altered=copy.deepcopy(batch);altered['observations']['pixels']=255-obs['pixels']
    a=agent.native.total_loss(native_batch,agent.network.params,key)[0]
    z=agent.native.total_loss(agent.prepare_batch(altered),agent.network.params,key)[0]
    assert abs(float(a-z))>1e-7
    agent,metrics=agent.update(batch)
    assert all(np.all(np.isfinite(x)) for x in metrics.values())
    changed=[np.any(np.asarray(x)!=np.asarray(y)) for (path,x),y in zip(jax.tree_util.tree_flatten_with_path(before)[0],jax.tree_util.tree_leaves(agent.network.params)) if 'ImageEncoder' in str(path) and 'modules_target_' not in str(path)]
    assert any(changed)
    # Source target update uses the pre-update online tree. Compute the same
    # EMA, including floating-point multiplication, rather than assuming an
    # algebraic identity is bit-exact under compiler fusion.
    for name in before:
        if name.startswith('modules_target_'):
            if name=='modules_target_actor_fast':
                # QAM allocates this unused module but never copies or updates it.
                close(before[name],agent.network.params[name])
                continue
            online=name.replace('modules_target_','modules_',1)
            expected=jax.jit(lambda a,b:jax.tree_util.tree_map(lambda x,y:x*agent.config['tau']+y*(1-agent.config['tau']),a,b))(before[online],before[name])
            close(expected,agent.network.params[name])
    restored=cls.from_state_dict(agent.state_dict())
    agent,metrics=agent.update(batch);restored,metrics2=restored.update(batch)
    close(flax.serialization.to_state_dict(agent.native),flax.serialization.to_state_dict(restored.native));close(metrics,metrics2)
    close(agent.sample_actions(obs,66),restored.sample_actions(obs,66))
    assert agent.sample_actions(obs,66).shape==(b,2)
    with pytest.raises(ValueError,match='pixels/state|declared'):
        agent.sample_actions(np.zeros((b,2),dtype='f'),66)


def test_sequence_image_packing_keeps_batch_horizon_and_checks_policy_inputs():
    cls=adapters.QAMAgent;r=np.random.RandomState(1)
    obs={'pixels':r.randint(0,256,(2,8,8,3),dtype=np.uint8)}
    agent=cls.create(1,obs,np.zeros((2,2),'f'),dict(actor_hidden_dims=(8,),value_hidden_dims=(8,),num_qs=2,flow_steps=2,horizon_length=3,action_chunking=True))
    b=dict(observations=obs,next_observations={'pixels':r.randint(0,256,(2,3,8,8,3),dtype=np.uint8)},actions=np.zeros((2,3,2),'f'),rewards=np.zeros((2,3),'f'),masks=np.ones((2,3),'f'),valid=np.ones((2,3),'f'))
    assert agent.prepare_batch(b)['next_observations'].shape==(2,3,192)
    with pytest.raises(ValueError,match='Only pixels'):
        agent.sample_actions(dict(obs,privileged_state=np.zeros((2,4))),1)


@pytest.mark.parametrize('cls',[adapters.FQLAgent,adapters.IFQLAgent])
def test_pixel_only_dictionary_preserves_explicit_native_impala_kernel(cls):
    r=np.random.RandomState(31);pixels=r.randint(0,256,(2,12,12,3),dtype=np.uint8);actions=r.normal(size=(2,2)).astype('f')
    cfg=dict(encoder='impala_debug',actor_hidden_dims=(8,8),value_hidden_dims=(8,8),flow_steps=2,num_samples=2)
    raw=cls.create(7,pixels,actions,cfg);wrapped=cls.create(7,{'pixels':pixels},actions,cfg)
    close(raw.network.params,wrapped.network.params)
    assert wrapped.config['encoder']=='impala_debug' and 'image_port' not in wrapped.config
    batch=dict(observations=pixels,next_observations=pixels,actions=actions,rewards=np.ones(2,'f'),masks=np.zeros(2,'f'))
    image_batch=dict(batch,observations={'pixels':pixels},next_observations={'pixels':pixels})
    raw,m=raw.update(batch);wrapped,n=wrapped.update(image_batch);close(m,n);close(raw.network.params,wrapped.network.params)
    close(raw.sample_actions(pixels,42),wrapped.sample_actions({'pixels':pixels},42))
    restored=cls.from_state_dict(wrapped.state_dict());close(restored.sample_actions({'pixels':pixels},42),wrapped.sample_actions({'pixels':pixels},42))
