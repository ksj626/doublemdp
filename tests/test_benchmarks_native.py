"""Actual isolated1.1 environment/data protocol, skipped when runtime absent."""
import json
import os
from pathlib import Path
import subprocess
import numpy as np
import pytest
from doublemdp.benchmarks import load
from doublemdp.benchmarks.inventory import ROOT


def _run(prefix,code):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MUJOCO_GL='osmesa',PYOPENGL_PLATFORM='osmesa',LD_LIBRARY_PATH=str(Path.home()/'miniforge3/envs/doublemdp-ogbench110/lib'))
    env['PYTHONPATH']=str(ROOT/('third_party/ogbench110' if prefix.name.endswith('ogbench110') else 'third_party/ogbench'))+os.pathsep+str(ROOT)
    return json.loads(subprocess.check_output([str(prefix/'bin/python'),'-c',code],env=env,cwd=ROOT,text=True).strip().splitlines()[-1])


def test_native110_success_timing_and_source_data_parity():
    native=Path.home()/'miniforge3/envs/doublemdp-ogbench110';modern=Path.home()/'miniforge3/envs/doublemdp-torch'
    raw=Path.home()/'doublemdp_outputs/datasets/ogbench/pointmaze-medium-navigate-v0.npz'
    if not (native/'bin/python').exists() or not raw.exists():pytest.skip('Isolated actual protocol runtime/data not installed')
    code='''import json,ogbench,numpy as np,importlib.metadata
name='pointmaze-medium-navigate-singletask-task1-v0'
env=ogbench.make_env_and_datasets(name,env_only=True);env.reset(seed=20261102)
goal=np.asarray(env.unwrapped.cur_goal_xy);tol=env.unwrapped._goal_tol
env.unwrapped.set_xy(goal+np.array([tol+.05,0]));ob,r,t,tr,info=env.step(np.array([-1.,0.]));env.close()
print(json.dumps({'version':importlib.metadata.version('ogbench'),'reward':r,'terminated':bool(t),'success':info['success'],'observation':ob.tolist()}))'''
    old=_run(native,code);new=_run(modern,code)
    assert old['version']=='1.1.0' and new['version']=='1.2.0'
    assert old['reward']==0 and old['terminated'] and old['success']==1
    assert new['reward']==-1 and not new['terminated'] and new['success']==0
    np.testing.assert_allclose(old['observation'],new['observation'])
    data_code=f'''import ogbench,json,numpy as np
from pathlib import Path
env,data,valid=ogbench.make_env_and_datasets('pointmaze-medium-navigate-singletask-task1-v0',dataset_dir={str(raw.parent)!r});env.close()
indices=np.array([0,100,999,10501,999999]);print(json.dumps({{key:data[key][indices].tolist() for key in ('observations','next_observations','actions','rewards','masks','terminals')}}))'''
    expected=_run(native,data_code)
    with load('ogbench:pointmaze-medium-navigate-singletask-task1-v0',path=raw,protocol_version='1.1.0') as source:
        actual=source.read([0,100,999,10501,999999])
        assert source.metadata['source_commit']=='22ec8574276b962db5b5447c647508c522ba7ec9'
        for key,value in expected.items():np.testing.assert_array_equal(actual[key],value)
