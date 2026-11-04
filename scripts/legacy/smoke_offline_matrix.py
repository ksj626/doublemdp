#!/usr/bin/env python3
"""Execute real shared-harness offline updates/evaluation/resume smoke cases.

These reduced-budget runs are integration evidence, never final experiments or
paper reproductions. Native-size means architecture/inference size, not budget.
"""
import argparse,concurrent.futures,copy,hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
JAX='/home/dmsdmswns/miniforge3/envs/doublemdp-jax/bin/python'
TORCH='/home/dmsdmswns/miniforge3/envs/doublemdp-torch/bin/python'
FLOW=['fql','ifql','qam','qsm_offline_port','qflow','qflow_advanced','rql','bdpo']
ALL=['bc','iql','rebrac','dac','diffusion_ql','idql',*[name for name in FLOW if name!='qflow_advanced']]
SUPPORTED=[*ALL,'qflow_advanced']  # an additional protocol, never baseline14
DATA={'bandit3d':'bandit3d_main_seed20261102.npz','complex_maze2d':'complex_maze2d_stitching_supported_seed20261102.npz','navigation3d':'navigation3d_stitching_supported_seed20261102.npz'}


def merge(base,extra):
    out=copy.deepcopy(base)
    for k,v in extra.items():out[k]=merge(out[k],v) if isinstance(v,dict) and isinstance(out.get(k),dict) else copy.deepcopy(v)
    return out


def config_for(name,task,args):
    method='qflow' if name=='qflow_advanced' else name
    spec=json.loads((ROOT/'configs/methods'/f'{method}.json').read_text())
    if name=='qflow_advanced':spec=merge(spec,spec['variants']['advanced'])
    agent=copy.deepcopy(spec['agent'])
    if method=='rql':agent['h']=1
    if spec['batch_kind']=='qam_sequence':agent.update(horizon_length=1,action_chunking=False)
    if method=='bdpo':
        agent.update(pretrain_steps=min(100,max(2,args.steps//10)),warmup_steps=min(50,max(1,args.steps//20)),eval_num_samples=1)
        agent['diffusion'].update(clip_sampler=True,x_min=-1.,x_max=1.)
        agent['critic'].update(num_samples=1,q_target='lcb',rho=.5)
    if not args.native_size:
        size=32
        if method in ('fql','ifql','qam','qsm_offline_port','qflow','rql'):
            agent.update(actor_hidden_dims=[size,size],value_hidden_dims=[size,size])
            for key,value in dict(ensemble_ct=2,num_qs=2,num_ensembles=2,flow_steps=3,diffusion_steps=3,time_dim=8,num_samples=2,best_of_n=1,time_embed_dim=8).items():
                if key in agent:agent[key]=value
        if method=='bdpo':
            agent['diffusion'].update(steps=3,mlp_hidden_dims=[size,size],resnet_hidden_dims=[size,size],time_dim=8)
            agent['critic'].update(hidden_dims=[size,size],ensemble_size=2)
        if method in ('bc','iql'):agent.update(hidden_dims=[size,size])
        if method=='rebrac':agent.update(hidden_dim=size,actor_n_hiddens=2,critic_n_hiddens=2)
        if method=='idql':agent.update(critic_hidden_dims=[size,size],actor_num_blocks=1,time_dim=8,T=3,N=2)
        if method=='dac':agent.update(hidden_dims=[size,size],time_dim=8,T=3,ddim_step=3,num_action_samples=2,num_q_samples=2,num_qs=2)
        if method=='diffusion_ql':agent.update(n_timesteps=3)
    batch=args.batch_size or (256 if args.native_size else 16)
    if method in ('fql','ifql','qam','qsm_offline_port','qflow','rql','bdpo'):agent['batch_size']=batch
    output=args.output/name/task
    return dict(method=method,source_variant='advanced' if name=='qflow_advanced' else None,
                env=task,profile='integration_smoke',scientific_status='smoke_not_reproduction',
                diagnostic_architecture='native_size' if args.native_size else 'explicit_small_smoke',
                strict_offline=True,seed=0,dataset=str(args.datasets/DATA[task]),reward='sparse',
                output=str(output),steps=args.steps,batch_size=batch,agent=agent,
                eval_episodes=args.episodes,eval_samples=64,evaluation_seed=91273,
                eval_interval=max(1,args.steps//2),save_interval=max(1,args.steps//2),log_interval=max(1,args.steps//4),
                skip_evaluation=args.skip_evaluation,
                record_video=args.record_video,
                protocol=dict(training_environment_interactions=0,sampling='common_uniform_eligible_transition_or_sequence_start',checkpoint_rule='smoke_final',training_steps=args.steps),
                keep_checkpoints=True)


def run_one(name,task,args):
    config=config_for(name,task,args);output=Path(config['output']);output.mkdir(parents=True,exist_ok=True)
    path=output/'requested_config.json';log=output/'runner.log';interpreter=TORCH if name=='diffusion_ql' else JAX
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',XLA_PYTHON_CLIENT_PREALLOCATE='false')
    start=time.monotonic();row=dict(method=name,task=task,output=str(output),profile='integration_smoke',native_size=args.native_size,status='running',command_interpreter=interpreter,steps=args.steps)
    if (output/'checkpoint.pkl').exists():
        raise RuntimeError(f'Refusing to reuse existing smoke output {output}; choose a fresh output path')
    budgets=[max(1,args.steps//2),args.steps] if args.resume else [args.steps]
    try:
        with log.open('w') as stream:
            for index,budget in enumerate(budgets):
                request=copy.deepcopy(config);request['steps']=budget
                path.write_text(json.dumps(request,indent=2)+'\n')
                command=[interpreter,'-m','doublemdp.train','--config',str(path)]
                if index:command+=['--resume',str(output/'checkpoint.pkl')]
                result=subprocess.run(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,timeout=args.timeout)
                if result.returncode:raise RuntimeError(f'trainer exit{result.returncode}; inspect {log}')
        status=json.loads((output/'status.json').read_text());assert status['status']=='complete' and status['step']==args.steps
        assert status['online_interactions']==0 and status['accounting']['training_environment_interactions']==0
        row.update(status='complete',resumed=bool(args.resume),accounting=status['accounting'],elapsed_seconds=time.monotonic()-start)
        final=output/f'evaluation_{args.steps}.json'
        if not args.skip_evaluation:
            if not final.exists():raise AssertionError('Requested final evaluation artifact missing')
            row['evaluation']=json.loads(final.read_text())
        row['synchronized_update_seconds']=[json.loads(s)['synchronized_update_seconds'] for s in (output/'metrics.jsonl').read_text().splitlines() if 'synchronized_update_seconds' in json.loads(s)] if (output/'metrics.jsonl').exists() else []
    except Exception as error:
        row.update(status='failed',error=repr(error),elapsed_seconds=time.monotonic()-start)
    return row


def render_one(name,task,args):
    """Reevaluate frozen checkpoints; archive previous evaluation artifacts."""
    output=args.output/name/task;checkpoint=output/'checkpoint.pkl';config=output/'config.json'
    def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
    frozen={'checkpoint':sha(checkpoint),'config':sha(config)}
    prefix=f'step_{args.steps:09d}'
    archive=output/'evaluation'/f'archive_before_video_refresh_{time.time_ns()}'
    files=list((output/'evaluation').glob(prefix+'*'))
    if (output/f'evaluation_{args.steps}.json').exists():files.append(output/f'evaluation_{args.steps}.json')
    archive.mkdir(parents=True)
    manifest=[]
    for source in files:
        if source.is_file():
            shutil.copy2(source,archive/source.name)
            manifest.append({'original_path':str(source),'archived_name':source.name,'sha256':sha(source)})
    (archive/'archive_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    interpreter=TORCH if name=='diffusion_ql' else JAX
    command=[interpreter,'-m','doublemdp.evaluate',str(output),'--episodes',str(args.episodes),'--record-video','--evaluation-seed','91273','--output',str(output/f'video_reevaluation_{args.steps}.json')]
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    start=time.monotonic();row=dict(method=name,task=task,output=str(output),profile='integration_smoke_video_refresh',status='running',frozen=frozen,archived_evaluation=str(archive))
    try:
        with (output/'video_refresh.log').open('w') as log:
            subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=args.timeout)
        assert frozen=={'checkpoint':sha(checkpoint),'config':sha(config)},'Evaluation mutated frozen training artifacts'
        videos=list((output/'evaluation').glob(prefix+'_episode*.mp4'));assert videos,'No genuine video artifact'
        row.update(status='complete',evaluation=json.loads((output/f'video_reevaluation_{args.steps}.json').read_text()),videos=[str(p) for p in videos])
    except Exception as error:row.update(status='failed',error=repr(error))
    row['elapsed_seconds']=time.monotonic()-start
    return row


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--datasets',type=Path,default=Path('/home/dmsdmswns/doublemdp_outputs/expansion/datasets/toys'))
    p.add_argument('--methods',default=','.join(FLOW));p.add_argument('--tasks',default=','.join(DATA));p.add_argument('--steps',type=int,default=20)
    p.add_argument('--episodes',type=int,default=2);p.add_argument('--batch-size',type=int);p.add_argument('--workers',type=int,default=1)
    p.add_argument('--timeout',type=int,default=1200);p.add_argument('--resume',action='store_true');p.add_argument('--native-size',action='store_true');p.add_argument('--skip-evaluation',action='store_true')
    p.add_argument('--record-video',action='store_true',help='Capture actual rendered evaluation videos, not generated illustrations')
    p.add_argument('--videos-only',action='store_true',help='Reevaluate existing frozen checkpoints; archive older same-step artifacts')
    args=p.parse_args();args.output=args.output.resolve();args.output.mkdir(parents=True,exist_ok=True)
    names=ALL if args.methods=='all' else args.methods.split(',');tasks=args.tasks.split(',')
    if set(names)-set(SUPPORTED) or set(tasks)-set(DATA):raise ValueError('Unknown requested method/task')
    if args.steps<2:raise ValueError('Smoke needs at least2updates')
    rows=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs={pool.submit(render_one if args.videos_only else run_one,n,t,args):(n,t) for n in names for t in tasks}
        for future in concurrent.futures.as_completed(jobs):
            row=future.result();rows.append(row)
            report='video_summary.json' if args.videos_only else 'summary.json'
            tmp=args.output/(report+'.tmp');tmp.write_text(json.dumps(dict(scientific_status='integration_smoke_not_final_results',runs=rows),indent=2)+'\n');tmp.replace(args.output/report)
            print(json.dumps({k:row[k] for k in ('method','task','status','elapsed_seconds')}),flush=True)
    return int(any(row['status']!='complete' for row in rows))

if __name__=='__main__':sys.exit(main())
