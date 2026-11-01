import copy
import numpy as np
import pytest
from doublemdp.benchmarks.common import ArraySource
from doublemdp.experiments.preprocessing import prepare_source,PendingPreprocessing
from doublemdp.experiments.configuration import resolve_config


def source():
    obs=np.arange(12,dtype=np.float32).reshape(6,2)
    return ArraySource(dict(observations=obs,next_observations=np.r_[obs[1:],obs[-1:]],actions=np.linspace(-1,1,6,dtype=np.float32)[:,None],next_actions=np.zeros((6,1),np.float32),rewards=np.array([1,2,3,4,5,6],np.float32),masks=np.array([1,1,0,1,1,0],np.float32),terminals=np.array([0,0,1,0,0,1],bool),next_action_valid=np.ones(6,bool)),dict(split='train',sha256='fixture'),seed=4)


def test_frozen_transforms_resume_and_original_arrays():
    raw=source();before={k:v.copy() for k,v in raw.arrays.items()}
    config=dict(method='iql',profile='native_reproduction',protocol=dict(reward_preprocessing='return_range_x1000',observation_normalization=True,action_clip_epsilon=1e-5))
    prepared=prepare_source(raw,config);batch=prepared.read(np.arange(6))
    expected=before['rewards'].copy();expected/=9.;expected*=1000.
    np.testing.assert_array_equal(batch['rewards'],expected)
    np.testing.assert_array_equal(batch['observations'],(before['observations']-before['observations'].mean(0))/(before['observations'].std(0)+1e-3))
    assert raw.samples_read==6 # fitting reads restored; only explicit train read remains
    assert prepared.metadata['observation_normalization']['mean']==[5.,6.]
    state=copy.deepcopy(prepared.state_dict());next_batch=prepared.sample(5)
    restored=prepare_source(source(),config);restored.load_state_dict(state)
    other=restored.sample(5)
    for key,value in next_batch.items():np.testing.assert_array_equal(value,other[key])
    for key,value in before.items():np.testing.assert_array_equal(value,raw.arrays[key])


@pytest.mark.parametrize('method',['dac','bdpo'])
def test_native_scan_end_semantics_and_resume(method):
    config=dict(method=method,profile='native_reproduction',protocol=dict(sampling='source_scan'))
    prepared=prepare_source(source(),config)
    rng=np.random.RandomState(4);order=np.arange(6);rng.shuffle(order);position=0
    for _ in range(5):
        if method=='bdpo':
            if position+4>=len(order):rng.shuffle(order);position=0
            indices=order[position:position+4];position+=4
        else:
            indices=order[position:position+4];position+=4
            if position>=len(order):rng.shuffle(order);position=0
        expected=source().read(indices)['observations'];actual=prepared.sample(4)['observations']
        np.testing.assert_array_equal(actual,expected)
    state=copy.deepcopy(prepared.state_dict());expected=prepared.sample(4)
    prepared.load_state_dict(state)
    np.testing.assert_array_equal(prepared.sample(4)['observations'],expected['observations'])


def test_unresolved_required_transforms_do_not_silently_become_native():
    with pytest.raises(PendingPreprocessing,match='reward preprocessing'):
        prepare_source(source(),dict(method='dac',profile='native_reproduction',protocol=dict(reward_preprocessing='inspect main task override beforelaunch')))
    with pytest.raises(PendingPreprocessing,match='release'):
        prepare_source(source(),dict(method='fql',profile='native_reproduction',protocol=dict(benchmark_version='1.1.0')))
    config=resolve_config('idql','toy:bandit3d',profile='native_reproduction')['config']
    assert config['profile']=='established_or_new_port' and config['protocol']['training_fraction']==1.
    assert len(prepare_source(source(),config))==6
    assert resolve_config('rql','toy:bandit3d')['config']['agent']['h']==1
    assert resolve_config('qam','toy:bandit3d')['config']['agent']['horizon_length']==1


def test_idql_paper_scheduler_and_current_controlled_schedule_are_distinct():
    cfg=resolve_config('idql','d4rl:halfcheetah-medium-v2','native_reproduction',source_profile='paper_budget')['config']
    assert cfg['agent']['training_schedule']=='paper_separate_2_to_1'
    assert cfg['agent']['paper_actor_batch_size']==1024 and cfg['agent']['paper_critic_batch_size']==256
    assert cfg['protocol']['actor_updates']==3000000 and cfg['protocol']['critic_updates']==1500000
    controlled=resolve_config('idql','d4rl:halfcheetah-medium-v2','controlled_comparison',source_profile='paper_budget')['config']
    assert 'actor_updates' not in controlled['protocol'] and 'status' not in controlled['protocol']
    assert 'training_schedule' not in controlled['agent']


def test_native_active_shard_indices_resume_and_controlled_global_uniform():
    from doublemdp.benchmarks.common import IndexedSource,tree_concat,tree_index
    from doublemdp.sampling import rql_native_batch,chunk_batch
    class Shards(IndexedSource):
        def __init__(self):
            super().__init__(dict(split='train',version='1.2.0'),seed=7)
            self.shards=[source(),source()]
            for key in ('observations','next_observations'):self.shards[1].arrays[key]+=100
            for shard in self.shards:shard.episode_starts=np.array([0,3]);shard.episode_ends=np.array([2,5])
            self.offsets=np.array([0,6,12]);self.active_index=0;self.last_step=0;self.sampling_schedule='source_cyclic'
        def __len__(self):return 12
        @property
        def active_source(self):return self.shards[self.active_index]
        def read(self,indices):return tree_index(tree_concat([x.arrays for x in self.shards]),np.asarray(indices))
        def prepare_step(self,step):self.last_step=step;self.active_index=(step//2)%2
        def state_dict(self):return dict(super().state_dict(),active_index=self.active_index,last_step=self.last_step)
        def load_state_dict(self,state):super().load_state_dict(state);self.active_index=state['active_index'];self.last_step=state['last_step']
    cfg=dict(method='rql',profile='native_reproduction',protocol={})
    prepared=prepare_source(Shards(),cfg);prepared.prepare_step(2)
    assert prepared.active_source.offset==6 and len(prepared.active_source)==6
    assert np.min(prepared.sample(20)['observations'])>=100
    assert np.min(rql_native_batch(prepared,3,1)['observations'])>=100
    assert np.min(chunk_batch(prepared,3,2,.99)['observations'])>=100
    state=copy.deepcopy(prepared.state_dict());expected=prepared.sample(7)
    restored=prepare_source(Shards(),cfg);restored.load_state_dict(state)
    np.testing.assert_array_equal(restored.sample(7)['observations'],expected['observations'])
    common=prepare_source(Shards(),dict(method='iql',profile='controlled_comparison',protocol={}))
    common.prepare_step(2);values=common.sample(100)['observations']
    assert values.min()<100 and values.max()>=100


@pytest.mark.parametrize('method',['idql','dac'])
def test_explicit_smoke_preprocessing_matches_native_d4rl_batches_and_resume(tmp_path,method):
    import h5py
    from doublemdp.benchmarks import load
    path=tmp_path/'offline.hdf5';obs=np.arange(80,dtype=np.float32).reshape(40,2)
    with h5py.File(path,'w') as file:
        values=dict(observations=obs,next_observations=obs+999,actions=np.linspace(-2,2,40,dtype=np.float32)[:,None],
                    rewards=np.arange(1,41,dtype=np.float32),terminals=np.zeros(40,bool),timeouts=np.arange(40)%10==9)
        for key,value in values.items():file[key]=value
    native_config=resolve_config(method,'d4rl:halfcheetah-medium-v2','native_reproduction')['config']
    smoke=copy.deepcopy(native_config);smoke.update(profile='integration_smoke',preprocessing_profile='native_reproduction')
    def opened(config):return prepare_source(load('d4rl:halfcheetah-medium-v2',path=path,seed=7),config)
    native,prepared,restored=opened(native_config),opened(smoke),opened(smoke)
    try:
        assert smoke['profile']=='integration_smoke' and prepared.config['profile']=='native_reproduction'
        assert prepared.metadata['run_profile']=='integration_smoke'
        assert prepared.metadata['prepared_profile']=='native_reproduction'
        assert native.identity==prepared.identity==restored.identity
        assert len(prepared)==(34 if method=='idql' else 36)
        if method=='dac':assert prepared.scan=='dac'
        first=prepared.read([0,1]);np.testing.assert_array_equal(first['next_observations'],obs[first['source_indices']+1])
        # Reset the read counter, then compare scan boundaries and private draws.
        prepared.load_state_dict(native.state_dict())
        for _ in range(3):
            left,right=native.sample(7),prepared.sample(7)
            for key,value in left.items():np.testing.assert_array_equal(right[key],value)
        state=copy.deepcopy(prepared.state_dict());restored.load_state_dict(state)
        for _ in range(4):
            left,right=native.sample(7),restored.sample(7)
            for key,value in left.items():np.testing.assert_array_equal(right[key],value)
    finally:
        for value in (native,prepared,restored):value.close()


def test_explicit_qam_preprocessing_preserves_negative_rewards_and_rejects_unknown_profile():
    raw=source();raw.arrays['rewards']=np.array([0,1,-2,0,7,0],np.float32)
    config=dict(method='qam',profile='integration_smoke',preprocessing_profile='native_reproduction',protocol=dict(reward_preprocessing='negative_indicator'))
    prepared=prepare_source(raw,config)
    np.testing.assert_array_equal(prepared.read(np.arange(6))['rewards'],[0,-1,-1,0,-1,0])
    assert config['profile']=='integration_smoke' and prepared.metadata['run_profile']=='integration_smoke'
    with pytest.raises(ValueError,match='Unknown preprocessing_profile'):
        prepare_source(source(),dict(config,preprocessing_profile='integration_smoke'))
