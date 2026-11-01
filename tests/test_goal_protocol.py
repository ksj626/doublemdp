"""Explicit common goal extension: source draws, frozen goals and pixel isolation."""
from pathlib import Path
from types import SimpleNamespace
import importlib.util
import copy
import numpy as np
import pytest
from doublemdp.benchmarks import load
from doublemdp.benchmarks.ogbench import OGBenchSource

ROOT=Path(__file__).resolve().parents[1]
POLICY=dict(sampler='ogbench_gcdataset_v1',current=.2,future=.5,random=.3,geometric=True,discount=.99,negative_reward=True)


def fixture(path,image=False):
    observations=np.arange(16,dtype=np.float32).reshape(8,2)
    if image:observations=np.broadcast_to(np.arange(8,dtype=np.uint8)[:,None,None,None],(8,6,6,3)).copy()
    arrays=dict(observations=observations,actions=np.zeros((8,2),np.float32),terminals=np.array([0,0,0,1,0,0,0,1]),qpos=np.full((8,2),9999,np.float32))
    np.savez(path,**arrays)
    return arrays


@pytest.mark.parametrize('geometric,probabilities',[(True,(.2,.5,.3)),(False,(.2,.5,.3)),(True,(1.,0.,0.)),(False,(0.,1.,0.))])
def test_goal_draws_rewards_and_next_rng_match_pinned_official_sampler(tmp_path,geometric,probabilities):
    spec=importlib.util.spec_from_file_location('official_gc_dataset',ROOT/'third_party/ogbench/impls/utils/datasets.py')
    official=importlib.util.module_from_spec(spec);spec.loader.exec_module(official)
    path=tmp_path/'goals.npz';arrays=fixture(path);policy=POLICY|dict(zip(('current','future','random'),probabilities))|dict(geometric=geometric)
    source=load('ogbench:pointmaze-medium-navigate-v0',path=path,seed=17,goal_sampling=policy)
    raw=source.indices;dataset=official.Dataset.create(observations=arrays['observations'][raw].copy())
    reference=SimpleNamespace(dataset=dataset,terminal_locs=source.episode_ends,config={'discount':.99})
    indices=np.tile(np.arange(len(source)),40)
    previous=np.random.get_state()
    try:
        np.random.seed(17)
        goal_indices=official.GCDataset.sample_goals(reference,indices,*probabilities,geometric)
        expected_rng=np.random.get_state()
    finally:np.random.set_state(previous)
    goals,rewards,masks=source._goals(indices)
    np.testing.assert_array_equal(goals,arrays['observations'][raw[goal_indices]])
    np.testing.assert_array_equal(rewards,(goal_indices==indices).astype(float)-1)
    np.testing.assert_array_equal(masks,(goal_indices!=indices).astype(float))
    actual_rng=source.rng.get_state()
    assert expected_rng[0]==actual_rng[0] and expected_rng[2:]==actual_rng[2:]
    np.testing.assert_array_equal(expected_rng[1],actual_rng[1])


def test_same_goal_across_transition_and_resume_without_global_rng_mutation(tmp_path):
    path=tmp_path/'goals.npz';fixture(path)
    source=load('ogbench:pointmaze-medium-navigate-v0',path=path,seed=21,goal_sampling=POLICY)
    checkpoint=copy.deepcopy(source.state_dict());global_state=np.random.get_state()
    expected=source.sample(32)
    restored=load('ogbench:pointmaze-medium-navigate-v0',path=path,seed=999,goal_sampling=POLICY)
    restored.load_state_dict(checkpoint);actual=restored.sample(32)
    for key in expected:np.testing.assert_array_equal(actual[key],expected[key])
    np.testing.assert_array_equal(actual['observations'][:,2:],actual['next_observations'][:,2:])
    np.testing.assert_array_equal(np.random.get_state()[1],global_state[1])
    assert np.random.get_state()[2:]==global_state[2:]
    changed=load('ogbench:pointmaze-medium-navigate-v0',path=path,goal_sampling=POLICY|{'discount':.95})
    with pytest.raises(ValueError,match='identity changed'):changed.load_state_dict(checkpoint)


def test_pixel_goal_and_explicit_oracle_goal_remain_separate_without_current_privileged_state(tmp_path,monkeypatch):
    path=tmp_path/'images.npz';fixture(path,image=True)
    source=load('ogbench:visual-antmaze-medium-navigate-v0',path=path,seed=8,goal_sampling=POLICY)
    batch=source.read([0,1,4]);obs=batch['observations']
    assert set(obs)=={'pixels'} and obs['pixels'].shape==(3,6,6,6)
    np.testing.assert_array_equal(obs['pixels'][...,3:],batch['next_observations']['pixels'][...,3:])
    # Precomputed legitimate *goal* representation in the separately named
    # oracle-goal inventory. The current qpos sentinel9999 never enters policy.
    def labels(self,source):self.preprocessed={'oracle_reps':np.arange(len(self)*2,dtype=np.float32).reshape(len(self),2)}
    monkeypatch.setattr(OGBenchSource,'_prepare_labels',labels)
    oracle=load('ogbench:visual-antmaze-medium-navigate-oraclerep-v0',path=path,seed=8,goal_sampling=POLICY)
    batch=oracle.read([0,1,4]);obs=batch['observations']
    assert set(obs)=={'pixels','state'} and obs['pixels'].shape[-1]==3 and obs['state'].shape==(3,2)
    assert not np.any(obs['state']==9999)
    np.testing.assert_array_equal(obs['state'],batch['next_observations']['state'])
    assert source.identity!=oracle.identity


def test_global_shard_start_sampling_has_explicit_shard_local_goals_and_exact_resume(tmp_path):
    import json
    from doublemdp.benchmarks import resolve
    from doublemdp.benchmarks.inventory import sha256
    from doublemdp.benchmarks.ogbench import ShardedOGBenchSource
    records=[]
    for shard in range(2):
        path=tmp_path/f'shard{shard}.npz';arrays=fixture(path)
        arrays['observations']+=100*shard
        np.savez(path,**arrays);np.savez(tmp_path/f'shard{shard}-val.npz',**arrays)
        records.append(dict(path=str(path),sha256=sha256(path),transitions=6))
    manifest=tmp_path/'manifest.json';manifest.write_text(json.dumps({'records':records}))
    spec=resolve('ogbench:pointmaze-medium-navigate-v0');spec.update(shards=2,transition_count=12)
    source=ShardedOGBenchSource(spec,manifest,seed=19,goal_sampling=POLICY)
    source.freeze_preprocessing();source.sample(7);state=copy.deepcopy(source.state_dict())
    expected=source.sample(64)
    restored=ShardedOGBenchSource(spec,manifest,seed=999,goal_sampling=POLICY)
    restored.freeze_preprocessing();restored.load_state_dict(state);actual=restored.sample(64)
    for key in expected:np.testing.assert_array_equal(expected[key],actual[key])
    obs=actual['observations']
    np.testing.assert_array_equal(obs[:,0]//100,obs[:,2]//100)


def test_all_thirteen_goal_profiles_use_the_same_explicit_h1_contract():
    from doublemdp.registry import METHODS
    from doublemdp.experiments.configuration import resolve_config
    for method in METHODS:
        for protocol in ('native_reproduction','established_or_new_port','controlled_comparison'):
            for suffix in ('','-oraclerep'):
                config=resolve_config(method,f'ogbench:pointmaze-medium-navigate{suffix}-v0',protocol)['config']
                assert config['profile']!='native_reproduction'
                assert config['data_options']['goal_sampling']==POLICY
                assert config['protocol']['sampling']=='common_uniform_eligible_transition_or_sequence_start'
                assert config['protocol']['goal_conditioning']['transition_horizon']==1
                assert config['metadata']['action_chunk_length']==1
                assert config['agent'].get('h',1)==1 and config['agent'].get('horizon_length',1)==1
                assert config['execution_requirements']['goal_conditioning']=='configured_explicit_common_goal_port'
                assert config['protocol']['goal_conditioning']['oracle_goal']==bool(suffix)


def test_actual_rql_and_qam_h1_adapters_keep_one_goal_with_correct_reward(tmp_path):
    from doublemdp.sampling import transition_batch,rql_transition_batch,chunk_batch
    path=tmp_path/'goals.npz';fixture(path)
    source=load('ogbench:pointmaze-medium-navigate-v0',path=path,seed=22,goal_sampling=POLICY)
    state=copy.deepcopy(source.state_dict());first=transition_batch(source,32,common=True)
    rql=rql_transition_batch(first)
    np.testing.assert_array_equal(rql['observations'][0,:,2:],rql['observations'][1,:,2:])
    np.testing.assert_array_equal(rql['rewards'][0],first['rewards']);np.testing.assert_array_equal(rql['rewards'][1],0)
    source.load_state_dict(state);qam=chunk_batch(source,32,1,.99,common=True)
    np.testing.assert_array_equal(qam['observations'],first['observations'])
    np.testing.assert_array_equal(qam['observations'][:,2:],qam['next_observations'][:,0,2:])
    np.testing.assert_array_equal(qam['rewards'][:,0],first['rewards'])
    np.testing.assert_array_equal(qam['masks'][:,0],first['masks'])
