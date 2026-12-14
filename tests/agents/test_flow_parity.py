"""Fixed-input source parity, native decisions, isolation and exact resume."""
import ast
import copy
import importlib.util
from pathlib import Path
import subprocess
import sys

import flax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from doublemdp.agents.flow import adapters

ROOT=Path(__file__).resolve().parents[2]
METHODS={
    'fbrac':(adapters.FBRACAgent,'qam','fbrac.py','FBRACAgent'),
    'fql':(adapters.FQLAgent,'fql','fql.py','FQLAgent'),
    'ifql':(adapters.IFQLAgent,'fql','ifql.py','IFQLAgent'),
    'qam':(adapters.QAMAgent,'qam','qam.py','QAMAgent'),
    'qsm_offline_port':(adapters.QSMOfflineAgent,'qam','dcgql.py','DCGQLAgent'),
    'qflow':(adapters.QFlowAgent,'qflow','qflow.py','QFlowAgent'),
    'qflow_advanced':(adapters.QFlowAdvancedAgent,'qflow','qflow_qamsetting.py','QFlowAgent'),
}


def upstream(name):
    cls,repo,filename,_=METHODS[name];source=ROOT/'third_party'/repo
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=source,text=True).strip()==adapters.SOURCES[name][2]
    saved={key:value for key,value in sys.modules.items() if key=='utils' or key.startswith('utils.')}
    for key in saved:del sys.modules[key]
    sys.path.insert(0,str(source))
    try:
        spec=importlib.util.spec_from_file_location('upstream_'+name,source/'agents'/filename)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(source))
        for key in list(sys.modules):
            if key=='utils' or key.startswith('utils.'):del sys.modules[key]
        sys.modules.update(saved)
    return module


def tree_close(left,right,atol=3e-6,rtol=3e-6):
    a,ta=jax.tree_util.tree_flatten(left);b,tb=jax.tree_util.tree_flatten(right)
    assert ta==tb
    for x,y in zip(a,b):
        if isinstance(x,str):
            assert x==y
        else:
            assert np.all(np.isfinite(x)) and np.all(np.isfinite(y))
            np.testing.assert_allclose(x,y,atol=atol,rtol=rtol)


def config_for(name,horizon=1):
    cfg={'actor_hidden_dims':(8,8),'value_hidden_dims':(8,8),'flow_steps':3,
         'diffusion_steps':3,'num_samples':4,'num_qs':3,'num_ensembles':2,'time_dim':4,
         'horizon_length':horizon,'action_chunking':horizon>1,'best_of_n':2,
         'time_embed_dim':4,'use_time_embed':True}
    if name=='qsm_offline_port':cfg.update(alpha=3.,inv_temp=2.)
    return cfg


def batch_for(horizon=1):
    random=np.random.RandomState(1701);n=6
    batch=dict(observations=random.normal(size=(n,3)).astype('f'),
               actions=np.tanh(random.normal(size=(n,2))).astype('f'),
               next_observations=random.normal(size=(n,3)).astype('f'),
               rewards=random.normal(size=n).astype('f'),masks=np.array([0,1,1,0,1,1],dtype='f'))
    if horizon>1:
        batch.update(actions=np.tanh(random.normal(size=(n,horizon,2))).astype('f'),
                     next_observations=random.normal(size=(n,horizon,3)).astype('f'),
                     rewards=random.normal(size=(n,horizon)).astype('f'),
                     masks=np.ones((n,horizon),dtype='f'),valid=np.ones((n,horizon),dtype='f'))
        batch['valid'][0,1:]=0;batch['masks'][0,:]=0
        batch['masks'][1,-1]=0
    return batch


def native_pair(name,horizon=1,images=False):
    cls,_,_,native_name=METHODS[name];batch=batch_for(horizon);cfg=config_for(name,horizon)
    if images:
        random=np.random.RandomState(101)
        batch['observations']=random.randint(0,256,(6,12,12,3),dtype=np.uint8)
        batch['next_observations']=random.randint(0,256,(6,12,12,3),dtype=np.uint8)
        cfg['encoder']='impala_debug'
    example_actions=batch['actions'][:,0] if horizon>1 else batch['actions']
    local=cls.create(13,batch['observations'],example_actions,cfg)
    module=upstream(name);native_cls=getattr(module,native_name)
    obs=batch['observations'];act=example_actions
    if local.batch_kind=='qam_sequence':obs,act=obs[0],act[0]
    ref=native_cls.create(13,obs,act,copy.deepcopy(dict(local.config)))
    return local,ref,local.prepare_batch(batch)


@pytest.mark.parametrize('name',list(METHODS))
def test_loss_gradient_adam_targets_rng_and_decision_match_upstream(name):
    horizon=3 if METHODS[name][0].batch_kind=='qam_sequence' else 1
    local,ref,batch=native_pair(name,horizon)
    tree_close(local.network.params,ref.network.params,0,0)
    key=jax.random.PRNGKey(211)
    tree_close(local.native.total_loss(batch,local.network.params,key),ref.total_loss(batch,ref.network.params,key))
    left=jax.grad(lambda params:local.native.total_loss(batch,params,key)[0])(local.network.params)
    right=jax.grad(lambda params:ref.total_loss(batch,params,key)[0])(ref.network.params)
    tree_close(left,right)
    for _ in range(2):
        native,info=local.native.update(batch);local=local.replace(native=native)
        ref,expected=ref.update(batch)
        tree_close(info,expected)
        tree_close(flax.serialization.to_state_dict(local.native),flax.serialization.to_state_dict(ref))
    obs=batch['observations'][0]
    expected=ref.sample_actions(obs,rng=key) if local.batch_kind=='qam_sequence' else ref.sample_actions(obs,seed=key)
    tree_close(local.sample_actions(obs,key).reshape(-1),expected.reshape(-1))
    assert int(local.updates)==2


@pytest.mark.parametrize('name',['fql','ifql'])
def test_native_image_encoder_loss_gradient_update_and_sampling(name):
    local,ref,batch=native_pair(name,images=True);key=jax.random.PRNGKey(5)
    tree_close(local.network.params,ref.network.params,0,0)
    tree_close(local.native.total_loss(batch,local.network.params,key),ref.total_loss(batch,ref.network.params,key))
    tree_close(jax.grad(lambda p:local.native.total_loss(batch,p,key)[0])(local.network.params),
               jax.grad(lambda p:ref.total_loss(batch,p,key)[0])(ref.network.params))
    local,info=local.update(batch);ref,expected=ref.update(batch)
    tree_close(info,expected)
    tree_close(local.sample_actions(batch['observations'][0],key),ref.sample_actions(batch['observations'][0],seed=key))


@pytest.mark.parametrize('name',list(METHODS))
def test_complete_state_resume_and_numeric_offline_update(name,monkeypatch):
    local,_,batch=native_pair(name)
    # Abort any simulator access if an update accidentally introduces collection.
    import gymnasium
    monkeypatch.setattr(gymnasium.Env,'step',lambda *a,**kw:pytest.fail('offline update called environment'))
    monkeypatch.setattr(gymnasium.Env,'reset',lambda *a,**kw:pytest.fail('offline update reset environment'))
    from doublemdp import toy
    monkeypatch.setattr(toy.PointMaze,'step',lambda *a,**kw:pytest.fail('offline update queried toy reward/dynamics'))
    local,_=local.update(batch)
    restored=type(local).from_state_dict(local.state_dict())
    continued,metrics=local.update(batch);resumed,other=restored.update(batch)
    tree_close(metrics,other,0,0)
    tree_close(continued.state_dict(),resumed.state_dict(),0,0)
    key=jax.random.PRNGKey(12)
    tree_close(continued.sample_actions(batch['observations'],key),resumed.sample_actions(batch['observations'],key),0,0)
    assert int(resumed.updates)==2


def test_fql_deploys_student_not_flow_teacher():
    agent,reference,batch=native_pair('fql');key=jax.random.PRNGKey(14)
    # The official sampler compiles noise generation, network application and
    # clipping together. An eager network call has a different GPU GEMM/fusion
    # boundary; compare the independent student formula at the native boundary.
    @jax.jit
    def student(native,observations,seed):
        noise_key,_=jax.random.split(seed)
        noise=jax.random.normal(noise_key,(*observations.shape[:-len(native.config['ob_dims'])],native.config['action_dim']))
        return jnp.clip(native.network.select('actor_onestep_flow')(observations,noise),-1,1)
    expected=student(agent.native,batch['observations'],key)
    tree_close(agent.sample_actions(batch['observations'],key),expected,0,0)
    tree_close(reference.sample_actions(batch['observations'],seed=key),expected,0,0)
    noise_key,_=jax.random.split(key);noise=jax.random.normal(noise_key,(6,2))
    teacher=agent.native.compute_flow_actions(batch['observations'],noise)
    assert not np.allclose(expected,teacher)


def test_ifql_batched_policy_is_exact_vmap_of_native_candidate_selection():
    agent,ref,batch=native_pair('ifql');key=jax.random.PRNGKey(56)
    keys=jax.random.split(key,6)
    expected=jax.vmap(lambda obs,k:ref.sample_actions(obs,seed=k))(batch['observations'],keys)
    tree_close(agent.sample_actions(batch['observations'],key),expected)


@pytest.mark.parametrize('name',list(METHODS))
def test_actor_gradient_does_not_train_critic_or_targets(name):
    agent,_,batch=native_pair(name);key=jax.random.PRNGKey(14)
    grads=jax.grad(lambda p:agent.native.actor_loss(batch,p,key)[0])(agent.network.params)
    for module,values in grads.items():
        if 'critic' in module or 'target_' in module or module=='modules_value':
            assert all(np.all(np.asarray(x)==0) for x in jax.tree_util.tree_leaves(values)),module
    assert any(np.any(np.asarray(x)!=0) for module,values in grads.items() if 'actor' in module and 'target' not in module for x in jax.tree_util.tree_leaves(values))


def test_qsm_fix_and_canonical_variant_identity_are_enforced():
    source=ROOT/'third_party/qam'
    subprocess.run(['git','merge-base','--is-ancestor','73135abd90e1b76944d68294314f2704c40725f0',adapters.SOURCES['qam'][2]],cwd=source,check=True)
    obs=np.zeros((2,3),dtype='f');act=np.zeros((2,2),dtype='f')
    with pytest.raises(ValueError,match='Canonical qam'):adapters.QAMAgent.create(1,obs,act,{'fql_alpha':3.})
    with pytest.raises(ValueError,match='relabeled DAC'):adapters.QSMOfflineAgent.create(1,obs,act,{'actor_loss_type':'dac'})
    with pytest.raises(ValueError,match='offline data only'):adapters.FQLAgent.create(1,obs,act,{'strict_offline':False})


def test_extracted_native_loss_update_and_sampler_asts_are_unchanged():
    for name,(_,repo,file,class_name) in METHODS.items():
        source=ast.parse((ROOT/'third_party'/repo/'agents'/file).read_text())
        local=ast.parse(Path(importlib.util.find_spec(adapters.SOURCES[name][0]).origin).read_text())
        a=next(n for n in source.body if isinstance(n,ast.ClassDef) and n.name==class_name)
        b=next(n for n in local.body if isinstance(n,ast.ClassDef) and n.name==class_name)
        assert ast.dump(a)==ast.dump(b),name


@pytest.mark.parametrize('name',list(METHODS))
def test_real_sampler_trace_preserves_exact_deployed_action(name):
    from doublemdp.agents.flow.traces import sample_trace
    horizon=3 if METHODS[name][0].batch_kind=='qam_sequence' else 1
    agent,_,batch=native_pair(name,horizon);key=jax.random.PRNGKey(661)
    obs=batch['observations'][0]
    trace=sample_trace(agent,obs,key)
    tree_close(trace['actions'],agent.sample_actions(obs,key))
    if name=='fql':
        assert 'latents' not in trace  # deployed student is one step, not teacher
    else:
        assert trace['latents'].shape[0]==(agent.config['diffusion_steps'] if name=='qsm_offline_port' else agent.config['flow_steps'])+1
        np.testing.assert_array_less(np.abs(trace['candidate_actions']),1.00001)


def test_qflow_explicit_paper_inner_width_and_public_tied_alternative():
    batch=batch_for();cfg=config_for('qflow');cfg['inner_hidden_dims']=(12,12)
    agent=adapters.QFlowAgent.create(4,batch['observations'],batch['actions'],cfg)
    model=agent.network.model_def
    assert tuple(model.modules['tc_critic'].hidden_dims)==(12,12)
    assert tuple(model.modules['critic'].hidden_dims)==(8,8)
    restored=adapters.QFlowAgent.from_state_dict(agent.state_dict())
    tree_close(agent.network.params,restored.network.params,0,0)
    cfg.pop('inner_hidden_dims');native=adapters.QFlowAgent.create(4,batch['observations'],batch['actions'],cfg)
    assert tuple(native.network.model_def.modules['tc_critic'].hidden_dims)==(8,8)
