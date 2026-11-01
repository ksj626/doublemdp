"""Source sequence parity and controlled reward/successor-exposure invariants."""
import importlib.util
from pathlib import Path
import numpy as np
from doublemdp.data import OfflineDataset
from doublemdp.sampling import transition_batch,chunk_batch,rql_transition_batch


def source(seed=31):
    n=11;obs=np.arange(n*2,dtype=np.float32).reshape(n,2)
    ends=np.isin(np.arange(n),[2,3,8,10]).astype('f')
    masks=np.ones(n,dtype='f');masks[[3,10]]=0
    return OfflineDataset(dict(observations=obs,next_observations=obs+.5,
        actions=obs/22,rewards=np.arange(n,dtype='f')/10,masks=masks,terminals=ends,
        route=np.arange(n)%2),seed=seed)


def test_qam_sampler_fixed_rng_native_parity():
    path=Path(__file__).resolve().parents[1]/'third_party/qam/utils/datasets.py'
    if not path.exists():
        import pytest
        pytest.skip('Pinned source clone is needed for native parity')
    spec=importlib.util.spec_from_file_location('qam_source_dataset',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    for horizon in (1,3,5):
        local=source();native=module.Dataset.create(**local.arrays)
        previous=np.random.get_state()
        try:
            np.random.seed(31);expected=native.sample_sequence(128,horizon,.97)
        finally:np.random.set_state(previous)
        actual=chunk_batch(local,128,horizon,.97)
        for name in expected:np.testing.assert_array_equal(actual[name],expected[name],err_msg=name)


def test_common_sampler_keeps_true_terminal_rewards_and_never_invents_successors():
    batch=transition_batch(source(),20000,common=True)
    assert not np.any((batch['next_action_valid']==0)&(batch['masks']!=0))
    chosen=(batch['observations'][:,0]/2).astype(int)
    assert set(chosen)==set(range(11))-{2,8}
    assert 3 in chosen and 10 in chosen
    counts=np.bincount(chosen,minlength=11)
    assert np.max(np.abs(counts[counts>0]/20000-1/9))<.01
    valid=batch['next_action_valid'].astype(bool)
    np.testing.assert_array_equal(batch['next_actions'][valid],source().arrays['actions'][chosen[valid]+1])


def test_all_batch_views_keep_identical_common_start_reward_route_and_terminal_marginals():
    plain=transition_batch(source(),4096,common=True)
    chunks=chunk_batch(source(),4096,1,.99,common=True)
    rql=rql_transition_batch(transition_batch(source(),4096,common=True))
    for name in ('rewards','masks','terminals'):
        np.testing.assert_array_equal(plain[name],chunks[name][:,0])
        np.testing.assert_array_equal(plain[name],rql[name][0])
    np.testing.assert_array_equal(plain['observations'],chunks['observations'])
    np.testing.assert_array_equal(plain['observations'],rql['observations'][0])
    np.testing.assert_array_equal(plain['next_observations'],rql['observations'][1])


def test_rejection_sampler_resume_exact():
    data=source();transition_batch(data,73,common=True);saved=data.state_dict()
    expected=transition_batch(data,143,common=True)
    restored=source();restored.load_state_dict(saved)
    for k,v in transition_batch(restored,143,common=True).items():np.testing.assert_array_equal(v,expected[k])


def test_image_chunks_preserve_uint8_and_examples_preserve_goal_rng():
    from doublemdp.benchmarks.common import ArraySource
    from doublemdp.train import example
    data=source();arrays={k:v for k,v in data.read(np.arange(len(data))).items()}
    pixels=np.arange(len(data)*4*4*3,dtype=np.uint8).reshape(len(data),4,4,3)
    arrays['observations']={'pixels':pixels,'state':arrays['observations']}
    arrays['next_observations']={'pixels':pixels+1,'state':arrays['next_observations']}
    class GoalSource(ArraySource):
        def read(self,indices):
            self.rng.uniform(size=len(indices))
            return super().read(indices)
    images=GoalSource(arrays,{},seed=4)
    before=images.state_dict();example(images);after=images.state_dict()
    assert after['samples_read']==before['samples_read']
    for a,b in zip(before['rng'],after['rng']):np.testing.assert_array_equal(a,b)
    chunks=chunk_batch(images,8,3,.99)
    assert chunks['next_observations']['pixels'].dtype==np.uint8
