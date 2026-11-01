#!/usr/bin/env python3
"""Download exact registered assets or run pinned official Robomimic extraction."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from doublemdp.benchmarks.inventory import ROOT,resolve,sha256,SOURCES


def download(spec,path):
    url=spec.get('dataset_url')
    if not url:raise ValueError('No directly registered asset; use the listed official preprocessing source')
    path=Path(path).resolve();path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        temporary=path.with_name(path.name+'.download')
        with urllib.request.urlopen(url,timeout=120) as response,temporary.open('wb') as output:
            expected=response.headers.get('Content-Length');written=0
            while block:=response.read(1024*1024):output.write(block);written+=len(block)
            if expected is not None and written!=int(expected):raise IOError(f'Incomplete HTTP download: {written}/{expected} bytes')
        if path.suffix in ('.hdf5','.h5'):
            import h5py
            with h5py.File(temporary,'r') as check:pass
        temporary.replace(path)
    record={'spec_id':spec['id'],'source_commit':spec['source_commit'],'url':url,'path':str(path),
        'sha256':sha256(path),'bytes':path.stat().st_size,'verified_at_unix':time.time()}
    path.with_suffix(path.suffix+'.download.json').write_text(json.dumps(record,indent=2)+'\n')
    return record


def extract(spec,input_path,output_path,*,interpreter=None,done_mode=2,limit=None):
    if spec['benchmark']!='robomimic' or spec['backend']=='real_robot':raise ValueError('Only simulator Robomimic state-to-observation extraction is valid')
    input_path=Path(input_path).resolve();output_path=Path(output_path).resolve()
    if output_path.exists():raise FileExistsError(output_path)
    if input_path.parent!=output_path.parent:raise ValueError('Official extractor writes output_name beside input; choose the same directory')
    interpreter=interpreter or str(Path(os.environ.get('DOUBLEMDP_ROBOMIMIC_ENV',str(Path.home()/'miniforge3/envs/doublemdp-robomimic')))/'bin/python')
    script=ROOT/'third_party/robomimic/robomimic/scripts/dataset_states_to_obs.py'
    command=[interpreter,str(script),'--dataset',str(input_path),'--output_name',output_path.name,'--done_mode',str(done_mode),'--compress']
    if spec['modality']=='image':command+=['--camera_names',*spec['camera_names'],'--camera_height',str(spec['image_resolution']),'--camera_width',str(spec['image_resolution'])]
    if 'dense' in spec['hdf5_type']:command+=['--shaped']
    if limit is not None:command+=['--n',str(limit)]
    env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']='';env['OMP_NUM_THREADS']='1';env['MUJOCO_GL']=os.environ.get('DOUBLEMDP_ROBOMIMIC_GL','osmesa')
    env['LD_LIBRARY_PATH']=str(Path(interpreter).parent.parent/'lib')+os.pathsep+env.get('LD_LIBRARY_PATH','')
    if env['MUJOCO_GL']=='osmesa':env['PYOPENGL_PLATFORM']='osmesa'
    else:env['MUJOCO_EGL_DEVICE_ID']=os.environ.get('MUJOCO_EGL_DEVICE_ID','0')
    env['PYTHONPATH']=str(ROOT/'third_party/robomimic')+os.pathsep+str(ROOT)
    subprocess.run(command,env=env,check=True)
    if limit is not None:
        import h5py
        import numpy as np
        with h5py.File(output_path,"a") as file:
            if "mask" in file:
                available=set(file["data"])
                for key in list(file["mask"]):
                    entries=[name for name in file["mask"][key][()] if (name.decode() if isinstance(name,bytes) else str(name)) in available]
                    del file["mask"][key];file["mask"][key]=np.asarray(entries,dtype="S")
    record={'spec_id':spec['id'],'source_commit':spec['source_commit'],'input_path':str(input_path),'input_sha256':sha256(input_path),
        'path':str(output_path),'sha256':sha256(output_path),'script_sha256':sha256(script),'command':command,'done_mode':done_mode,
        'reward_timing':'successor state; official extractor','shaped':'dense' in spec['hdf5_type'],
        'next_observations':'official stored-state replay; final recorded action executed','limit_demos':limit,'filter_keys':'unchanged official membership; partial extraction intersects filters with available demos',
        'scope':'partial preprocessing integration' if limit is not None else 'full dataset preprocessing',
        'policy_observation_keys':spec['observation_keys'],'training_interactions':0,'preprocessing_simulator_steps':'one final action per selected demo'}
    output_path.with_suffix(output_path.suffix+'.preprocessing.json').write_text(json.dumps(record,indent=2)+'\n')
    return record


if __name__=='__main__':
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='operation',required=True)
    fetch=sub.add_parser('download');fetch.add_argument('--spec',required=True);fetch.add_argument('--output',required=True)
    prep=sub.add_parser('extract');prep.add_argument('--spec',required=True);prep.add_argument('--input',required=True);prep.add_argument('--output',required=True)
    prep.add_argument('--interpreter');prep.add_argument('--done-mode',type=int,choices=[0,1,2],default=2);prep.add_argument('--limit-demos',type=int)
    args=parser.parse_args();spec=resolve(args.spec)
    result=download(spec,args.output) if args.operation=='download' else extract(spec,args.input,args.output,interpreter=args.interpreter,done_mode=args.done_mode,limit=args.limit_demos)
    print(json.dumps(result,indent=2))
