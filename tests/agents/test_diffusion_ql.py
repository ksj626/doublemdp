from copy import deepcopy
import numpy as np
import torch
from doublemdp.agents.diffusion.diffusion_ql.agent import DiffusionQLAgent,FixedBatch
from tests.helpers.native_sources import dql_source,batch


def close(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:close(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):close(x,y)
    elif isinstance(a,torch.Tensor):torch.testing.assert_close(a,b,rtol=2e-5,atol=2e-6)
    elif isinstance(a,np.ndarray):np.testing.assert_array_equal(a,b)
    else:assert a==b


def test_native_dql_losses_gradients_optimizers_noise_selection_and_exact_resume():
    torch.set_num_threads(1)
    src=dql_source();b=batch();cfg=dict(step_start_ema=0,update_ema_every=1,lr_decay=True,scheduler_interval=2,lr_maxt=20)
    agent=DiffusionQLAgent.create(7,b['observations'],b['actions'],cfg)
    kwargs={k:v for k,v in agent.config.items() if k not in ('scheduler_interval','candidate_count')}
    torch.manual_seed(7);ref=src.Diffusion_QL(3,2,**kwargs)
    close(agent.native.actor.state_dict(),ref.actor.state_dict())
    # Source one call with2updates vs wrapper2 numeric calls, including its native cosine cadence.
    torch.set_rng_state(agent.rng_torch);np.random.set_state(agent.rng_numpy)
    expected=ref.train(FixedBatch(b,'cpu'),iterations=2,batch_size=5)
    for i in range(2):
        _,info=agent.update(b)
        for k,v in info.items():np.testing.assert_allclose(v,expected[k][i],rtol=2e-5,atol=2e-6)
    for name in ('actor','critic','ema_model','critic_target','actor_optimizer','critic_optimizer','actor_lr_scheduler','critic_lr_scheduler'):
        close(getattr(agent.native,name).state_dict(),getattr(ref,name).state_dict())
    torch.manual_seed(19);np.random.seed(19)
    expected=np.stack([ref.sample_action(o) for o in b['observations']])
    np.testing.assert_allclose(agent.sample_actions(b['observations'],seed=19),expected,rtol=2e-5,atol=2e-6)
    restored=DiffusionQLAgent.from_state_dict(agent.state_dict());agent.update(b);restored.update(b)
    close(agent.state_dict(),restored.state_dict())


def test_dql_image_encoder_gradient_and_resume():
    torch.set_num_threads(1);b=batch();rng=np.random.RandomState(1)
    for name in ('observations','next_observations'):
        b[name]={'pixels':rng.randint(0,256,(5,8,8,3),dtype=np.uint8),'state':b[name][:,:1]}
    agent=DiffusionQLAgent.create(6,b['observations'],b['actions'],dict(candidate_count=2))
    before=deepcopy(agent.native.actor.model.encoder.state_dict());agent.update(b)
    assert any(not torch.equal(before[k],v) for k,v in agent.native.actor.model.encoder.state_dict().items())
    assert agent.sample_actions(b['observations'],seed=5).shape==(5,2)
    restored=DiffusionQLAgent.from_state_dict(agent.state_dict());agent.update(b);restored.update(b)
    close(agent.state_dict(),restored.state_dict())


def test_native_trace_exact_endpoint_all_candidates_and_readonly_rng():
    from doublemdp.agents.diffusion.diffusion_ql.agent import DiffusionQLAgent
    from tests.helpers.native_sources import batch
    b=batch();agent=DiffusionQLAgent.create(0,b['observations'],b['actions'],dict(n_timesteps=3,candidate_count=4))
    before=agent.state_dict()
    for count in (1,4):
        expected=agent.sample_actions(b['observations'],seed=19,num_samples=count)
        trace=agent.sample_trace(b['observations'],seed=19,num_samples=count)
        np.testing.assert_array_equal(trace['actions'],expected)
        np.testing.assert_array_equal(trace['trace'],trace['candidate_traces'][np.arange(len(expected)),trace['candidate_indices']])
        np.testing.assert_array_equal(np.clip(trace['trace'][:,-1],-1,1),expected)
        assert trace['candidate_traces'].shape[1]==count
    assert torch.equal(agent.rng_torch,before['rng_torch'])
    assert agent.counters==before['counters']
