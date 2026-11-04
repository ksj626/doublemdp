"""Raw caching must leave native row selection, normalization and resume exact."""
import copy
import os
import h5py
import numpy as np
import pytest
from doublemdp.benchmarks.hdf5 import D4RLSource
from doublemdp.experiments.configuration import resolve_config
from doublemdp.experiments.preprocessing import prepare_source


def offline_file(path):
    rng=np.random.RandomState(17);n=40
    with h5py.File(path,'w') as stream:
        values=dict(observations=rng.randn(n,3).astype(np.float32),
                    next_observations=rng.randn(n,3).astype(np.float32)+100,
                    actions=rng.uniform(-2,2,(n,2)).astype(np.float32),
                    rewards=np.arange(n,dtype=np.float32),
                    terminals=np.arange(n)%13==12,timeouts=np.arange(n)%10==9)
        for key,value in values.items():stream.create_dataset(key,data=value,compression='gzip')


@pytest.mark.parametrize('method',['bc','iql','rebrac','dac','diffusion_ql','idql','bdpo'])
def test_cached_native_batches_and_restored_scan_are_bit_identical(tmp_path,method):
    path=tmp_path/'offline.hdf5';offline_file(path)
    config=resolve_config(method,'d4rl:halfcheetah-medium-v2','native_reproduction')['config']
    cached=D4RLSource('d4rl:halfcheetah-medium-v2',path,seed=7)
    streamed=D4RLSource('d4rl:halfcheetah-medium-v2',path,seed=7,cache_bytes=0)
    try:
        assert cached.identity==streamed.identity and cached.read_cache['bytes']>0
        assert not streamed._row_cache
        left,right=prepare_source(cached,config),prepare_source(streamed,config)
        assert left.identity==right.identity
        for indices in ([7,0,7,1],[],list(range(len(left)))):
            a,b=left.read(indices),right.read(indices)
            for key in a:np.testing.assert_array_equal(a[key],b[key])
        for _ in range(8):
            a,b=left.sample(7),right.sample(7)
            for key in a:np.testing.assert_array_equal(a[key],b[key])
        state=copy.deepcopy(left.state_dict())
        expected=left.sample(7);right.load_state_dict(state)
        actual=right.sample(7)
        for key in expected:np.testing.assert_array_equal(actual[key],expected[key])
        for array in cached._row_cache.values():assert not array.flags.writeable
        # Returned batches are copies; user transforms cannot mutate raw bytes.
        batch=left.read([0]);batch['actions'][:]=987
        np.testing.assert_array_equal(left.read([0])['actions'],right.read([0])['actions'])
    finally:
        cached.close();streamed.close()


def test_cache_bound_and_raw_file_mutation_are_enforced(tmp_path):
    path=tmp_path/'offline.hdf5';offline_file(path)
    with D4RLSource('d4rl:halfcheetah-medium-v2',path,cache_bytes=321) as source:
        assert source.read_cache['bytes']==320
        assert source.read_cache['fields']==['actions']
        assert source._take(source.file['rewards'],[3,0,3]).tolist()==[3,0,3]
        source.verify_immutable()
        original=path.stat()
        os.utime(path,ns=(original.st_atime_ns,original.st_mtime_ns+1000000000))
        with pytest.raises(ValueError,match='Immutable D4RL source changed'):source.verify_immutable()


def test_named_observation_arrays_cache_without_dtype_or_order_changes(tmp_path):
    path=tmp_path/'named.hdf5';offline_file(path)
    with h5py.File(path,'a') as stream:
        del stream['observations'];group=stream.create_group('observations')
        group['z']=np.arange(40,dtype=np.int16)[:,None]
        group['a']=np.arange(80,dtype=np.float64).reshape(40,2)
    with D4RLSource('d4rl:halfcheetah-medium-v2',path) as cached, D4RLSource('d4rl:halfcheetah-medium-v2',path,cache_bytes=0) as streamed:
        a,b=cached.read([7,2,7]),streamed.read([7,2,7])
        for key in a:np.testing.assert_array_equal(a[key],b[key])
