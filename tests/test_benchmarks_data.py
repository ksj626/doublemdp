import json
from pathlib import Path
import numpy as np
import pytest
h5py=pytest.importorskip("h5py")
from doublemdp.benchmarks import load,resolve
from doublemdp.benchmarks.common import FrozenNormalizer


def test_d4rl_boundaries_successor_actions_and_terminal_reward(tmp_path):
    path=tmp_path/"legacy.hdf5"
    with h5py.File(path,"w") as f:
        for key,value in {"observations":np.arange(12).reshape(6,2),"actions":np.arange(6)[:,None],
            "rewards":[0,9,0,0,0,0],"terminals":[0,1,0,0,0,0],"timeouts":[0,0,0,1,0,1]}.items():f[key]=value
    source=load("d4rl:hopper-medium-v2",path=path)
    batch=source.read(np.arange(len(source)))
    assert batch["source_indices"].tolist()==[0,1,2,4]
    assert batch["rewards"].tolist()==[0,9,0,0]
    assert batch["terminals"].tolist()==[False,True,True,True]
    assert batch["masks"].tolist()==[1,0,1,1]
    assert batch["next_action_valid"].tolist()==[True,False,True,True]
    assert not batch["next_observation_valid"][1]
    state=source.state_dict();expected=source.sample(8);source.load_state_dict(state);actual=source.sample(8)
    np.testing.assert_array_equal(actual["source_indices"],expected["source_indices"])
    source.close()


def test_explicit_timeout_successor_is_retained_but_action_never_crosses_reset(tmp_path):
    path=tmp_path/"explicit.hdf5"
    with h5py.File(path,"w") as f:
        for key,value in {"observations":np.array([[0],[1],[9]]),"next_observations":np.array([[1],[2],[10]]),
            "actions":np.array([[.1],[.2],[.9]]),"rewards":[0,0,1],"terminals":[0,0,1],"timeouts":[0,1,0]}.items():f[key]=value
    with load("d4rl:hopper-medium-v2",path=path,preprocessing="boundary_safe") as source:
        batch=source.read([1])
        assert batch["next_observations"].item()==2
        assert batch["masks"].item()==1 and batch["truncated"].item()
        assert not batch["next_action_valid"].item()


def _robo_file(path):
    with h5py.File(path,"w") as f:
        data=f.create_group("data");data.attrs["env_args"]=json.dumps({"env_name":"Lift","type":1,"env_kwargs":{}})
        for i in range(2):
            demo=data.create_group(f"demo_{i}")
            demo["actions"]=np.full((3,2),i,dtype=np.float32)
            demo["rewards"]=[0,0,1]
            demo["dones"]=[0,0,1]
            for group in ("obs","next_obs"):
                obs=demo.create_group(group)
                obs["robot0_eef_pos"]=np.full((3,3),i*100,dtype=np.float32)
                obs["object"]=np.full((3,10),1234,dtype=np.float32)
                obs["agentview_image"]=np.full((3,4,4,3),17+i,dtype=np.uint8)
        f["mask/train"]=np.array([b"demo_0"]);f["mask/valid"]=np.array([b"demo_1"])


def test_robomimic_filter_image_keys_real_success_and_resume(tmp_path):
    path=tmp_path/"robot.hdf5";_robo_file(path)
    with load("robomimic:lift/ph/image",path=path,observation_keys=["robot0_eef_pos","agentview_image"]) as source:
        batch=source.read([2,0,2])
        assert len(source)==3 and batch["observations"]["pixels"].dtype==np.uint8
        assert "object" not in batch["observations"]
        assert batch["next_action_valid"].tolist()==[False,True,False]
        assert batch["terminated"].tolist()==[True,False,True]
        with pytest.raises(ValueError,match="privileged"):
            load("robomimic:lift/ph/image",path=path,observation_keys=["object"])
    with load("robomimic:lift/ph/low_dim",path=path,observation_keys=["robot0_eef_pos"],split="valid") as heldout:
        assert heldout.read([0])["observations"][0,0]==100
        with pytest.raises(ValueError,match="training split"):FrozenNormalizer.fit(heldout)


def test_robomimic_missing_rewards_are_not_fabricated(tmp_path):
    path=tmp_path/"robot.hdf5";_robo_file(path)
    with h5py.File(path,"a") as f:del f["data/demo_0/rewards"]
    with pytest.raises(ValueError,match="legitimate reward"):
        load("robomimic:lift/ph/low_dim",path=path,observation_keys=["robot0_eef_pos"])
    with load("robomimic:lift/ph/low_dim",path=path,observation_keys=["robot0_eef_pos"],require_rewards=False) as source:
        assert "rewards" not in source.read([0])


def test_official_ogbench_reward_parity_and_no_env_during_read(tmp_path,monkeypatch):
    ogbench=pytest.importorskip("ogbench")
    spec=resolve("ogbench:pointmaze-medium-navigate-singletask-task1-v0")
    env=ogbench.make_env_and_datasets(spec["api_name"],env_only=True);env.reset(seed=3)
    goal=np.asarray(env.unwrapped.cur_goal_xy).copy();env.close()
    qpos=np.zeros((7,2));qpos[1]=goal
    arrays={"observations":np.arange(28,dtype=np.float32).reshape(7,4),"actions":np.arange(14,dtype=np.float32).reshape(7,2),
        "terminals":np.array([0,0,1,0,0,0,1]),"qpos":qpos,"qvel":np.zeros((7,2))}
    path=tmp_path/"tiny.npz";np.savez(path,**arrays);np.savez(tmp_path/"tiny-val.npz",**arrays)
    reference_env,reference,_=ogbench.make_env_and_datasets(spec["api_name"],dataset_path=str(path));reference_env.close()
    source=load(spec,path=path)
    monkeypatch.setattr(ogbench,"make_env_and_datasets",lambda *a,**k:(_ for _ in ()).throw(AssertionError("Environment callback during training data read")))
    batch=source.read(np.arange(len(source)))
    for key in ("observations","next_observations","actions","rewards","masks","terminals"):
        np.testing.assert_array_equal(batch[key],reference[key])
    np.testing.assert_array_equal(batch["next_actions"],arrays["actions"][[1,2,4,5,6]])
    assert batch["next_action_valid"].all()
    assert batch["masks"][1]==0 and batch["terminals"][1]


def test_goal_conditioning_requires_explicit_relabel_policy_and_stacks_within_episode(tmp_path):
    arrays={"observations":np.arange(12,dtype=np.float32).reshape(6,2),"actions":np.zeros((6,2)),"terminals":[0,0,1,0,0,1]}
    path=tmp_path/"gc.npz";np.savez(path,**arrays)
    with pytest.raises(ValueError,match="explicit goal_sampling"):
        load("ogbench:pointmaze-medium-navigate-v0",path=path)
    source=load("ogbench:pointmaze-medium-navigate-v0",path=path,frame_stack=3,goal_sampling={"current":1,"future":0,"random":0,"negative_reward":True})
    batch=source.read([2])
    np.testing.assert_array_equal(batch["observations"],np.tile(arrays["observations"][3],6)[None])
    assert batch["rewards"].item()==0 and batch["masks"].item()==0


def test_sharded_source_validates_all_files_and_resumes_cycle(tmp_path):
    from doublemdp.benchmarks.ogbench import ShardedOGBenchSource
    from doublemdp.benchmarks.inventory import sha256
    spec=resolve('ogbench:pointmaze-medium-navigate-v0');spec.update(shards=2,transition_count=4)
    records=[]
    for shard in range(2):
        arrays={'observations':np.full((3,2),shard,np.float32),'actions':np.full((3,2),shard,np.float32),'terminals':[0,0,1]}
        path=tmp_path/f'shard{shard}.npz';np.savez(path,**arrays);np.savez(tmp_path/f'shard{shard}-val.npz',**arrays)
        records.append({'path':str(path),'sha256':sha256(path),'transitions':2})
    manifest=tmp_path/'manifest.json';manifest.write_text(json.dumps({'records':records}))
    kwargs=dict(goal_sampling={'current':1,'future':0,'random':0},sampling_schedule='source_cyclic',shard_interval=3)
    source=ShardedOGBenchSource(spec,manifest,**kwargs);source.prepare_step(3)
    assert source.active_index==1 and source.sample(4)['actions'].min()==1
    state=source.state_dict();expected=source.sample(7)
    restored=ShardedOGBenchSource(spec,manifest,**kwargs);restored.load_state_dict(state)
    np.testing.assert_array_equal(expected['source_indices'],restored.sample(7)['source_indices'])
    assert restored.active_index==1 and len(restored.metadata['validation_records'])==2
    manifest.write_text(json.dumps({'records':records[:1]}))
    with pytest.raises(ValueError,match='all 2 source shards'):ShardedOGBenchSource(spec,manifest,**kwargs)


def test_flow_merge_physical_bounds_normalize_before_clipping_and_invert_once(tmp_path):
    from doublemdp.evaluate import _action_transform
    path=tmp_path/'merge.hdf5'
    with h5py.File(path,'w') as f:
        for key,value in {'observations':np.zeros((4,2)),'actions':np.array([[-1.5],[.75],[1.5],[0.]]),
            'rewards':np.zeros(4),'terminals':np.zeros(4),'timeouts':[0,0,0,1]}.items():f[key]=value
    with load('d4rl:flow-merge-random-v0',path=path) as source:
        batch=source.read([0,1,2])
        np.testing.assert_array_equal(batch['actions'].ravel(),[-1.,.5,1.])
        np.testing.assert_array_equal(batch['next_actions'].ravel(),[.5,1.,0.])
        np.testing.assert_array_equal(_action_transform(batch['actions'],source.metadata).ravel(),[-1.5,.75,1.5])
        assert source.metadata['action_normalization']['std']==1.5


def test_absolute_robot_commands_require_and_preserve_explicit_bounds(tmp_path):
    from doublemdp.evaluate import _action_transform
    path=tmp_path/'absolute.hdf5';_robo_file(path)
    with h5py.File(path,'a') as f:
        for name in ('demo_0','demo_1'):f[f'data/{name}/actions_abs']=np.array([[2.,-.5],[3.,.5],[4.,1.]])
    kwargs=dict(path=path,observation_keys=['robot0_eef_pos'],action_key='actions_abs')
    with pytest.raises(ValueError,match='explicit finite action_bounds'):load('robomimic:lift/ph/low_dim',**kwargs)
    with load('robomimic:lift/ph/low_dim',**kwargs,action_bounds={'low':[2.,-1.],'high':[4.,1.],'source':'fixed workspace fixture'}) as source:
        batch=source.read([0,1,2]);np.testing.assert_array_equal(batch['actions'],[[-1.,-.5],[0.,.5],[1.,1.]])
        np.testing.assert_array_equal(_action_transform(batch['actions'],source.metadata),[[2.,-.5],[3.,.5],[4.,1.]])
        assert not batch['next_action_valid'][-1] and np.all(batch['next_actions'][-1]==0)
    with pytest.raises(ValueError,match='do not contain'):load('robomimic:lift/ph/low_dim',**kwargs,action_bounds={'low':-1,'high':1})
