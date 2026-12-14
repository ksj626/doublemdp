"""FAC author parity, frozen-density lifecycle, and analytic divergence checks."""
import ast
import importlib.util
import json
from pathlib import Path
import sys

import flax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from doublemdp.agents.flow.fac.agent import FACAgent
from doublemdp.agents.flow.fac import native

ROOT=Path(__file__).resolve().parents[2]


def upstream():
    saved={k:v for k,v in sys.modules.items() if k=='utils' or k.startswith('utils.')}
    for key in saved:del sys.modules[key]
    sys.path.insert(0,str(ROOT/'third_party/fac'))
    try:
        spec=importlib.util.spec_from_file_location('fac_author_reference',ROOT/'third_party/fac/agents/fac.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
        for key in list(sys.modules):
            if key=='utils' or key.startswith('utils.'):del sys.modules[key]
        sys.modules.update(saved)
    return module


def close(a,b):
    left,shape=jax.tree_util.tree_flatten(a);right,other=jax.tree_util.tree_flatten(b)
    assert shape==other
    for x,y in zip(left,right):np.testing.assert_allclose(x,y,rtol=4e-6,atol=4e-6)


def batch():
    rng=np.random.RandomState(19)
    return dict(observations=rng.normal(size=(4,3)).astype('f'),
                next_observations=rng.normal(size=(4,3)).astype('f'),
                actions=np.tanh(rng.normal(size=(4,2))).astype('f'),
                rewards=rng.normal(size=4).astype('f'),masks=np.array([1,0,1,1],dtype='f'))


@pytest.mark.parametrize('density_method,threshold',[
    ('exact','batch_adaptive'),('hutch-rade','dataset_wide_constant')])
def test_author_two_stage_loss_gradient_ema_sampler_and_exact_resume(density_method,threshold):
    data=batch()
    cfg=dict(actor_hidden_dims=(8,8),bc_hidden_dims=(8,8),value_hidden_dims=(8,8),
             flow_steps=3,logp_hutch_probes=3,logp_method=density_method,fac_threshold=threshold)
    local=FACAgent.create(5,data['observations'],data['actions'],cfg)
    reference=upstream().FACAgent.create(5,data['observations'],data['actions'],dict(local.config))
    close(flax.serialization.to_state_dict(local.native),flax.serialization.to_state_dict(reference))
    ac_before=local.native.ac_network
    for _ in range(2):
        local,metrics=local.pretrain(data)
        reference,expected=reference.update(data,mode='train_bc')
        close(metrics,expected)
    close(local.native.ac_network,ac_before)
    frozen_bc=flax.serialization.to_state_dict(local.native.bc_network)
    key=jax.random.PRNGKey(31)
    logs=local.estimate_logp(data['observations'],data['actions'],key)
    close(logs,reference.logprob_given_actions(data['observations'],data['actions'],key,mode=density_method))
    data.update(estimated_logp=logs,estimated_logp_min=jnp.full_like(logs,logs.min()))
    loss=lambda p:local.native.total_loss(data,p,'train_ac',rng=key)
    author_loss=lambda p:reference.total_loss(data,p,'train_ac',rng=key)
    close(loss(local.network.params),author_loss(reference.ac_network.params))
    close(jax.grad(lambda p:loss(p)[0])(local.network.params),
          jax.grad(lambda p:author_loss(p)[0])(reference.ac_network.params))
    old=local.network.params['modules_target_critic']
    local,metrics=local.update(data)
    reference,expected=reference.update(data,'train_ac')
    close(metrics,expected)
    close(flax.serialization.to_state_dict(local.native),flax.serialization.to_state_dict(reference))
    close(local.network.params['modules_target_critic'],jax.tree_util.tree_map(
        lambda p,t:local.config['tau']*p+(1-local.config['tau'])*t,local.network.params['modules_critic'],old))
    close(flax.serialization.to_state_dict(local.native.bc_network),frozen_bc)
    close(local.sample_actions(data['observations'],key),reference.sample_actions(data['observations'],key))
    close(local.sample_trace(data['observations'][0],key)['actions'],local.sample_actions(data['observations'][0],key))
    resumed=FACAgent.from_state_dict(local.state_dict())
    actual,metrics=local.update(data);restored,other=resumed.update(data)
    close(metrics,other)
    close(flax.serialization.to_state_dict(actual.native),flax.serialization.to_state_dict(restored.native))


def test_inverse_flow_density_and_hutchinson_trace_have_correct_sign_and_scale():
    # v_t(x)=c*x: inverse Euler z=(1-c/F)^F*x and integrated divergence=A*c.
    # Diagonal Jacobian makes each Rademacher Hutchinson draw exact.
    from types import SimpleNamespace
    scale=.25;steps=4;dim=3
    class Network:
        def select(self,name):
            assert name=='bc_flow'
            return lambda obs,x,t,**kw:scale*x
    fake=SimpleNamespace(config=dict(flow_steps=steps,encoder=None,logp_hutch_probes=2),bc_network=Network(),
        make_divergence_exact=native.FACAgent.make_divergence_exact,
        make_divergence_hutchinson=native.FACAgent.make_divergence_hutchinson)
    actions=jnp.array([[.1,.2,-.3],[.4,-.5,.6]])
    z=(1-scale/steps)**steps*actions
    expected=-.5*jnp.sum(z*z,-1)-.5*dim*jnp.log(2*jnp.pi)-dim*scale
    for method in ('exact','hutch-rade'):
        actual=native.FACAgent.logprob_given_actions.__wrapped__(fake,jnp.zeros((2,2)),actions,jax.random.PRNGKey(6),method)
        close(actual,expected)


def test_author_algorithm_class_is_unchanged_and_missing_cache_is_rejected():
    trees=[ast.parse(path.read_text()) for path in (ROOT/'third_party/fac/agents/fac.py',ROOT/'doublemdp/agents/flow/fac/native.py')]
    classes=[next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=='FACAgent') for tree in trees]
    assert ast.dump(classes[0])==ast.dump(classes[1])
    data=batch();agent=FACAgent.create(0,data['observations'],data['actions'],
        dict(actor_hidden_dims=(4,),value_hidden_dims=(4,),bc_hidden_dims=(4,),flow_steps=2))
    with pytest.raises(ValueError,match='density cache'):
        agent.update(data)


@pytest.mark.parametrize('mode',['online','self_regularized','functional_regularized','crossq'])
def test_target_ablations_keep_frozen_behavior_conservative_term_and_resume(mode):
    data=batch()
    cfg=dict(actor_hidden_dims=(8,8),bc_hidden_dims=(8,8),value_hidden_dims=(8,8),
        flow_steps=2,target_learning=dict(mode=mode,self_regularized_steps=2,reference_period=2,normalization_warmup=0))
    agent=FACAgent.create(6,data['observations'],data['actions'],cfg)
    agent,_=agent.pretrain(data)
    density=agent.estimate_logp(data['observations'],data['actions'],4)
    data.update(estimated_logp=density,estimated_logp_min=jnp.full_like(density,density.min()))
    frozen=flax.serialization.to_state_dict(agent.native.bc_network)
    agent,metrics=agent.update(data)
    assert all(np.isfinite(np.asarray(x)).all() for x in metrics.values())
    close(flax.serialization.to_state_dict(agent.native.bc_network),frozen)
    assert 'critic/conservative_penalty' in metrics
    if mode=='self_regularized':
        assert metrics['target_learning/critic_steps']==2
        assert metrics['critic/regularization']>0
    restored=FACAgent.from_state_dict(agent.state_dict())
    agent,metrics=agent.update(data);restored,expected=restored.update(data)
    close(metrics,expected)
    close(flax.serialization.to_state_dict(agent.native),flax.serialization.to_state_dict(restored.native))
    close(flax.serialization.to_state_dict(agent.native.bc_network),frozen)


@pytest.mark.parametrize('native_encoder',[False,True])
def test_image_density_and_joint_action_port_update_restore(native_encoder):
    data=batch();rng=np.random.RandomState(38)
    for name in ('observations','next_observations'):
        pixels=rng.randint(0,256,(4,12,12,3),dtype=np.uint8)
        data[name]={'pixels':pixels} if native_encoder else {'pixels':pixels,'state':rng.normal(size=(4,2)).astype('f')}
    # The common H>1 adapter presents each complete flattened action chunk.
    data['actions']=np.concatenate([data['actions']]*3,-1)
    cfg=dict(actor_hidden_dims=(8,),bc_hidden_dims=(8,),value_hidden_dims=(8,),flow_steps=2,
             logp_method='hutch-rade',logp_hutch_probes=2,encoder='impala_debug' if native_encoder else None)
    agent=FACAgent.create(3,data['observations'],data['actions'],cfg)
    agent,_=agent.pretrain(data)
    density=agent.estimate_logp(data['observations'],data['actions'],9)
    data.update(estimated_logp=density,estimated_logp_min=jnp.full_like(density,density.min()))
    agent,metrics=agent.update(data)
    assert all(np.isfinite(np.asarray(x)).all() for x in metrics.values())
    restored=FACAgent.from_state_dict(agent.state_dict())
    close(agent.sample_actions(data['observations'],42),restored.sample_actions(data['observations'],42))
    agent,metrics=agent.update(data);restored,expected=restored.update(data)
    close(metrics,expected)


def test_reported_profiles_preserve_domain_settings_and_paper_protocol_exceptions():
    spec=json.loads((ROOT/'configs/methods/fac.json').read_text())
    tasks=spec['task_overrides']
    assert len(tasks)==78
    for name,row in tasks.items():
        image=name.startswith('visual-')
        mujoco=name.startswith(('halfcheetah-','hopper-','walker2d-'))
        assert row['agent']['epoch_flow_proxy']==(125 if image or mujoco else 250)
        assert row['protocol']['eval_episodes']==25
        assert row['protocol']['training_steps']==(500000 if image else 1000000)
    ant=tasks['antmaze-large-play-v2']['agent']
    assert (ant['fac_alpha'],ant['fac_lambda'],ant['fac_threshold'])==(5.,.03,'dataset_wide_constant')
    human=tasks['humanoidmaze-medium-navigate-singletask-task2-v0']['agent']
    assert (human['fac_alpha'],human['fac_lambda'],human['q_agg'],human['logp_method'])==(.5,.3,'mean','hutch-rade')
    cube=tasks['visual-cube-single-play-singletask-task1-v0']
    assert cube['agent']['encoder']=='impala_small'
    assert cube['data']['frame_stack']==3 and cube['data']['p_aug']==.5
