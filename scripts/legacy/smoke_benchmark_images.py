#!/usr/bin/env python3
"""Real Robomimic image data, 20 offline updates, resume, held-out rollout/video.

Reduced networks and solver/candidate counts are explicit integration settings,
not core-benchmark scores or paper reproductions.
"""
import argparse
import concurrent.futures
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.legacy.smoke_offline_matrix import config_for,JAX,TORCH,ROOT
from doublemdp.registry import METHODS
from doublemdp.benchmarks.inventory import sha256


def run(method,args,cores):
    options=SimpleNamespace(native_size=False,steps=args.steps,batch_size=8,output=args.output,datasets=Path('/home/dmsdmswns/doublemdp_outputs/expansion/datasets/toys'),episodes=1,skip_evaluation=True,record_video=True)
    config=config_for(method,'bandit3d',options);output=args.output/method
    config.update(env='robomimic:lift/ph/image',data={'id':'robomimic:lift/ph/image'},dataset=str(args.dataset),output=str(output),
        evaluation_seed=20261102,eval_interval=args.steps,keep_checkpoints=True,video_stride=4,video_fps=5,
        scientific_status='partial_real_image_data_integration_not_core_benchmark_result',
        data_identity={'sha256':sha256(args.dataset),'scope':'two official extracted demos; train filter selects only demo_1'})
    if method=='diffusion_ql':config['agent'].update(candidate_count=2)
    if method=='dac':config['agent']['ddim_step']=config['agent']['T']
    output.mkdir(parents=True,exist_ok=True);request=output/'requested_config.json';log=output/'runner.log';start=time.time()
    result={'method':method,'output':str(output),'profile':'real_image_integration_only','dataset_sha256':config['data_identity']['sha256'],'steps':args.steps,'native_reproduction':False,'training_interactions':0}
    if (output/'checkpoint.pkl').exists():return {**result,'status':'blocked_existing_output','reason':'choose fresh output directory'}
    interpreter=TORCH if method=='diffusion_ql' else JAX
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',XLA_PYTHON_CLIENT_PREALLOCATE='false',PYTHONPATH=str(ROOT))
    prefix=['taskset','-c',','.join(map(str,cores)),interpreter]
    try:
        with log.open('w') as stream:
            for index,budget in enumerate((args.steps//2,args.steps)):
                partial=copy.deepcopy(config);partial['steps']=budget;request.write_text(json.dumps(partial,indent=2)+'\n')
                cmd=prefix+['-m','doublemdp.train','--config',str(request)]
                if index:cmd+=['--resume',str(output/'checkpoint.pkl')]
                subprocess.run(cmd,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=args.timeout)
            subprocess.run(prefix+['-m','doublemdp.evaluate',str(output),'--episodes','1','--record-video','--output',str(output/f'evaluation_{args.steps}.json')],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=args.timeout)
        status=json.loads((output/'status.json').read_text());evaluation=json.loads((output/f'evaluation_{args.steps}.json').read_text())
        result.update(status='complete_integration',resumed=True,checkpoint_sha256=sha256(output/'checkpoint.pkl'),evaluation=evaluation,accounting=status['accounting'])
    except Exception as error:result.update(status='failed',error=repr(error),log=str(log))
    result['elapsed_seconds']=time.time()-start;(output/'image_integration.json').write_text(json.dumps(result,indent=2)+'\n');return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);parser.add_argument('--dataset',type=Path,default=Path('/home/dmsdmswns/doublemdp_outputs/datasets/robomimic/lift/ph/image_integration_2demos.hdf5'))
    parser.add_argument('--methods',default=','.join(METHODS));parser.add_argument('--steps',type=int,default=20);parser.add_argument('--workers',type=int,default=2);parser.add_argument('--timeout',type=int,default=1800);args=parser.parse_args()
    if args.steps<2:raise ValueError('Resume integration requires at least2steps')
    args.output.mkdir(parents=True,exist_ok=True);cores=sorted(os.sched_getaffinity(0));rows=[]
    summary=args.output/"summary.json"
    if summary.exists():rows=[row for row in json.loads(summary.read_text())["runs"] if row["method"] not in args.methods.split(",")]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(run,method,args,cores[(i%args.workers)*2:(i%args.workers)*2+2]) for i,method in enumerate(args.methods.split(','))]
        for future in concurrent.futures.as_completed(futures):
            row=future.result();rows.append(row);(args.output/'summary.json').write_text(json.dumps({'scope':'partial real image integration, no full benchmark reproduction','runs':rows},indent=2)+'\n');print(row['method'],row['status'],flush=True)
    return int(any(row['status']!='complete_integration' for row in rows))


if __name__=='__main__':raise SystemExit(main())
