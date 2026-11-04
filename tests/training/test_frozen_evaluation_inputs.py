"""Evaluation inputs must match the checkpoint's frozen training representation."""
import json
import numpy as np
import pytest

from doublemdp.evaluate import _make_evaluation_env
from doublemdp.benchmarks import load
from doublemdp.benchmarks.worker import _robomimic_camera_options


def _robot_file(path):
    h5py=pytest.importorskip('h5py')
    with h5py.File(path,'w') as file:
        data=file.create_group('data')
        data.attrs['env_args']=json.dumps(dict(env_name='Lift',type=1,env_kwargs=dict(
            camera_names=['agentview','robot0_eye_in_hand'],camera_heights=[12,12],camera_widths=[18,18])))
        for name in ('demo_0','demo_1'):
            demo=data.create_group(name)
            demo['actions']=np.zeros((2,2),np.float32);demo['rewards']=[0,1];demo['dones']=[0,1]
            for group in ('obs','next_obs'):
                demo[f'{group}/robot0_eef_pos']=np.zeros((2,3),np.float32)
                demo[f'{group}/robot0_gripper_qpos']=np.ones((2,2),np.float32)
                for camera in ('agentview','robot0_eye_in_hand'):
                    demo[f'{group}/{camera}_image']=np.zeros((2,12,18,3),np.uint8)
        file['mask/train']=np.array([b'demo_1'])


def test_robomimic_frozen_key_order_and_selected_camera_geometry(tmp_path,monkeypatch):
    path=tmp_path/'images.hdf5';_robot_file(path)
    keys=['robot0_gripper_qpos','robot0_eye_in_hand_image','robot0_eef_pos']
    with load('robomimic:lift/ph/image',path=path,observation_keys=keys) as source:
        state=source.state_dict();metadata=source.metadata
        monkeypatch.setattr('doublemdp.benchmarks.make_eval_env',lambda spec,**options:options)
        config=dict(data=dict(id=metadata['spec_id']),dataset=str(path))
        options=_make_evaluation_env(config,metadata)
        assert options['observation_keys']==keys
        assert options['camera_names']==['robot0_eye_in_hand']
        assert options['camera_heights']==[12] and options['camera_widths']==[18]
        assert options['training_demos']==['demo_1']
        assert options['dataset_path']==str(path)
        source.load_state_dict(state)  # Evaluator construction cannot change frozen identity/RNG.
        for name,value in dict(observation_keys=list(reversed(keys)),camera_names=['agentview'],
                               camera_heights=84,action_key='actions_abs',frame_stack=2,
                               dataset_path=str(tmp_path/'different.hdf5')).items():
            with pytest.raises(ValueError,match='conflicts with frozen'):
                _make_evaluation_env({**config,'evaluation_env_options':{name:value}},metadata)
        equivalent=_make_evaluation_env({**config,'evaluation_env_options':{'camera_heights':12}},metadata)
        assert equivalent['camera_heights']==[12]


def test_worker_uses_saved_shapes_and_rejects_wrong_camera_mapping(tmp_path):
    h5py=pytest.importorskip('h5py');path=tmp_path/'images.hdf5';_robot_file(path)
    keys=['robot0_eye_in_hand_image','agentview_image']
    with h5py.File(path,'r') as file:
        options=_robomimic_camera_options(file,keys,demos=['demo_1'])
        assert options==dict(camera_names=['robot0_eye_in_hand','agentview'],camera_heights=[12,12],camera_widths=[18,18])
        assert _robomimic_camera_options(file,keys,camera_heights=12)==options
        with pytest.raises(ValueError,match='camera_heights'):
            _robomimic_camera_options(file,keys,camera_heights=84)
        with pytest.raises(ValueError,match='camera_names'):
            _robomimic_camera_options(file,keys,camera_names=list(reversed(options['camera_names'])))


def test_ogbench_frame_stack_and_runtime_are_frozen(monkeypatch):
    monkeypatch.setattr('doublemdp.benchmarks.make_eval_env',lambda spec,**options:options)
    config=dict(data=dict(id='ogbench:pointmaze-medium-navigate-v0'))
    metadata=dict(frame_stack=3,version='1.1.0')
    assert _make_evaluation_env(config,metadata)==dict(frame_stack=3,protocol_version='1.1.0')
    for override in ({'frame_stack':1},{'protocol_version':'1.2.0'}):
        with pytest.raises(ValueError,match='conflicts with frozen'):
            _make_evaluation_env({**config,'evaluation_env_options':override},metadata)
