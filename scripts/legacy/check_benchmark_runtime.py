#!/usr/bin/env python3
"""Actual reset/step/render/codec probes, never labeled learned-policy rollouts."""
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from doublemdp.benchmarks import make_eval_env,resolve
from doublemdp.benchmarks.inventory import sha256


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--spec',action='append',required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--dataset-path');parser.add_argument('--steps',type=int,default=3);args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True);records={}
    import imageio.v2 as imageio
    for name in args.spec:
        spec=resolve(name);env=None;start=time.time();identifier=name.replace(':','_').replace('/','_');record={'spec_id':name,'probe_policy':'zero action runtime probe','learned_policy':False,'training_interactions':0}
        try:
            options={'dataset_path':args.dataset_path} if spec['benchmark']=='robomimic' else {}
            if spec['benchmark']!='ogbench':options.update(timeout=120,log_path=str(args.output/(identifier+'.log')))
            env=make_eval_env(spec,**options);obs,_=env.reset(seed=20261102)
            video=args.output/(identifier+'.mp4');steps=0
            with imageio.get_writer(video,fps=10,codec='libx264',macro_block_size=1) as writer:
                for t in range(args.steps):
                    action=np.zeros(env.action_space.shape,np.float32) if hasattr(env.action_space,'low') else 0
                    obs,reward,term,trunc,info=env.step(action);steps+=1
                    try:frame=env.render(width=320,height=240)
                    except TypeError:frame=env.render()
                    frame=np.asarray(frame)
                    if frame.ndim!=3 or frame.dtype!=np.uint8:raise ValueError('Not an actual uint8 RGB frame')
                    writer.append_data(frame)
                    if term or trunc:break
            record.update(status='runtime_video_checked',reset=True,step=True,render=True,video_encoding=True,
                frame_shape=list(frame.shape),video=str(video),video_sha256=sha256(video),evaluation_interactions=steps,
                runtime=getattr(env,'runtime',{'ogbench':'1.2.0'}),renderer='live SUMO coordinates rendered schematically' if spec['backend']=='flow' else 'simulator',
                observation_shapes={k:list(np.shape(v)) for k,v in obs.items()} if isinstance(obs,dict) else list(np.shape(obs)))
        except Exception as error:record.update(status='blocked',error=repr(error))
        finally:
            if env is not None:env.close()
        record['elapsed_seconds']=time.time()-start;records[name]=record
        (args.output/'runtime.json').write_text(json.dumps(records,indent=2)+'\n');print(name,record['status'],flush=True)


if __name__=='__main__':main()
