"""Every declared shard is prepared before optimization; swaps are numeric only."""
import copy
import json
import numpy as np
import pytest
from doublemdp.benchmarks import ogbench as adapter
from doublemdp.benchmarks.inventory import resolve, sha256
from doublemdp.experiments.preprocessing import load_legacy_sharded_source


def fixture(tmp_path, image=False):
    spec=resolve('ogbench:pointmaze-medium-navigate-singletask-task1-v0')
    spec.update(shards=2,transition_count=4,modality='image' if image else 'state')
    records=[]
    for i in range(2):
        for suffix,offset in (('',0),('-val',10)):
            value=i+offset+1
            arrays=dict(observations=np.full((3,4,4,3) if image else (3,2),value,np.uint8 if image else np.float32),
                        actions=np.full((3,2),value+2,np.float32),terminals=np.array([0,0,1]),
                        qpos=np.full((3,2),value,np.float32),qvel=np.zeros((3,2),np.float32))
            np.savez(tmp_path/f'shard{i}{suffix}.npz',**arrays)
        path=tmp_path/f'shard{i}.npz'
        records.append(dict(path=str(path),sha256=sha256(path),transitions=2))
    path=tmp_path/'manifest.json'
    path.write_text(json.dumps(dict(records=records[::-1],shards=[r['path'] for r in records],total_transitions=4)))
    return spec,path


class Labels:
    def preprocess_labels(self,batch):
        return dict(rewards=batch['qpos'][:,0].copy(),masks=np.ones(len(batch['qpos']),np.float32))
    def close(self):pass


def forbidden(*args,**kwargs):raise AssertionError('Simulator constructed after preprocessing freeze')


def test_concurrent_first_npz_load_publishes_only_complete_unique_numeric_cache(tmp_path,monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import threading
    import time
    from doublemdp.benchmarks import common
    arrays=dict(observations=np.arange(131072,dtype=np.float32).reshape(-1,4),actions=np.arange(32768,dtype=np.int64))
    path=tmp_path/'parallel.npz';np.savez_compressed(path,**arrays)
    start=threading.Barrier(8);guard=threading.Lock();active=0;peak=0;calls=0
    original=common.shutil.copyfileobj
    def delayed_copy(*args,**kwargs):
        nonlocal active,peak,calls
        with guard:active+=1;peak=max(peak,active);calls+=1
        try:
            time.sleep(.025) # Deliberately overlap first loads; old shared .tmp races.
            return original(*args,**kwargs)
        finally:
            with guard:active-=1
    monkeypatch.setattr(common.shutil,'copyfileobj',delayed_copy)
    def load(_):
        start.wait();loaded,metadata=common.immutable_npz_arrays(path)
        assert all(isinstance(value,np.memmap) for value in loaded.values())
        for key,value in arrays.items():np.testing.assert_array_equal(loaded[key],value)
        return metadata
    with ThreadPoolExecutor(max_workers=8) as pool:results=list(pool.map(load,range(8)))
    assert peak==1 and calls==len(arrays)
    assert all(result==results[0] for result in results)
    assert not list(tmp_path.rglob('*.tmp'))


def test_interrupted_npz_extraction_never_publishes_a_partial_member(tmp_path,monkeypatch):
    from doublemdp.benchmarks import common
    path=tmp_path/'interrupted.npz';values=np.arange(32,dtype=np.float32);np.savez(path,observations=values)
    original=common.shutil.copyfileobj
    def interrupted(source,destination,**kwargs):
        destination.write(source.read(16));raise OSError('simulated extraction interruption')
    monkeypatch.setattr(common.shutil,'copyfileobj',interrupted)
    with pytest.raises(OSError,match='interruption'):common.immutable_npz_arrays(path)
    assert not list(tmp_path.rglob('*.npy')) and not list(tmp_path.rglob('*.tmp'))
    monkeypatch.setattr(common.shutil,'copyfileobj',original)
    loaded,_=common.immutable_npz_arrays(path)
    np.testing.assert_array_equal(loaded['observations'],values)


def test_all_train_validation_caches_frozen_then_swap_and_resume_without_simulator(tmp_path,monkeypatch):
    spec,path=fixture(tmp_path,image=True);calls=[]
    monkeypatch.setattr(adapter,'make_eval_env',lambda *a,**k:(calls.append(k),Labels())[1])
    options=dict(seed=17,protocol_version='1.1.0',sampling_schedule='source_cyclic',shard_interval=3)
    source=adapter.ShardedOGBenchSource(spec,path,**options).freeze_preprocessing()
    assert len(calls)==4 and source.metadata['preprocessing_frozen']
    records=source.metadata['frozen_preprocessing_records'];assert len(records)==4
    assert all(r['label_cache']['protocol_version']=='1.1.0' for r in records)
    monkeypatch.setattr(adapter,'make_eval_env',forbidden)
    source.prepare_step(3)
    assert isinstance(source.active.raw['observations'],np.memmap)
    assert isinstance(source.active.preprocessed['rewards'],np.memmap)
    assert np.all(source.sample(8)['observations']['pixels']==1)
    state=copy.deepcopy(source.state_dict());expected=source.sample(8)
    restored=adapter.ShardedOGBenchSource(spec,path,**options).freeze_preprocessing()
    restored.load_state_dict(state)
    np.testing.assert_array_equal(restored.sample(8)['source_indices'],expected['source_indices'])
    restored.prepare_step(6);assert np.all(restored.sample(8)['observations']['pixels']==2)
    assert restored.metadata['frozen_preprocessing_sha256']==source.metadata['frozen_preprocessing_sha256']


@pytest.mark.parametrize('damage',['missing','changed'])
def test_frozen_cache_missing_or_changed_never_falls_back_to_environment(tmp_path,monkeypatch,damage):
    from pathlib import Path
    spec,path=fixture(tmp_path)
    monkeypatch.setattr(adapter,'make_eval_env',lambda *a,**k:Labels())
    source=adapter.ShardedOGBenchSource(spec,path,protocol_version='1.1.0').freeze_preprocessing()
    record=source.metadata['frozen_preprocessing_records'][1]['label_cache'];manifest=Path(record['manifest'])
    if damage=='missing':manifest.unlink()
    else:
        labels=np.load(manifest.parent/'rewards.npy').copy();labels+=1;np.save(manifest.parent/'rewards.npy',labels)
    monkeypatch.setattr(adapter,'make_eval_env',forbidden)
    with pytest.raises((RuntimeError,ValueError),match='Frozen OGBench label cache missing|cache changed'):
        source.read([2])


def test_legacy_sorted_cycle_sparse_rewards_unclipped_actions_and_rng_resume(tmp_path,monkeypatch):
    import importlib
    inventory_module=importlib.import_module('doublemdp.benchmarks.inventory')
    from ogbench import relabel_utils
    from doublemdp.sampling import rql_native_batch
    spec,path=fixture(tmp_path)
    monkeypatch.setattr(inventory_module,'inventory',lambda:[spec])
    monkeypatch.setattr(adapter,'make_eval_env',lambda *a,**k:Labels())
    monkeypatch.setattr(relabel_utils,'relabel_dataset',lambda name,env,batch:batch.update(env.preprocess_labels(batch)))
    config=dict(method='rql',env=spec['api_name'],shard_manifest=str(path),seed=4,sparse=True,shard_interval=3)
    source=load_legacy_sharded_source(config)
    assert source.source.metadata['shard_order']=='sorted_path'
    assert source.metadata['preprocessing_frozen'] and source.clip is None
    assert source.source.active_index is None
    monkeypatch.setattr(adapter,'make_eval_env',forbidden)
    source.prepare_step(1);first=rql_native_batch(source,4,1)
    assert np.all(first['observations']==1) and np.all(first['actions']==3) and np.all(first['rewards']==-1)
    source.prepare_step(3);second=rql_native_batch(source,4,1)
    assert np.all(second['observations']==2) and np.all(second['actions']==4)
    state=copy.deepcopy(source.state_dict());expected=rql_native_batch(source,4,1)
    restored=load_legacy_sharded_source(config);restored.load_state_dict(state)
    actual=rql_native_batch(restored,4,1)
    for key,value in expected.items():np.testing.assert_array_equal(actual[key],value)
