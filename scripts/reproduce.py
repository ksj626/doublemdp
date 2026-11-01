#!/usr/bin/env python3
"""Resolve an exact task/source profile, then execute or enqueue its immutable run."""
import argparse,json,os,subprocess,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from doublemdp.experiments.configuration import resolve_config,config_hash
from doublemdp.logging import write_json
from doublemdp.registry import METHODS,PROTOCOLS
from doublemdp.sweep import connect,enqueue,interpreter_for


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method',choices=METHODS);p.add_argument('--task');p.add_argument('--dataset',type=Path)
    p.add_argument('--profile',choices=PROTOCOLS,default='native_reproduction');p.add_argument('--source-profile')
    p.add_argument('--seed',type=int,default=0);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--overrides',type=Path);p.add_argument('--gpu',help='Explicitly allocated GPU ID, or cpu; resume retains the recorded allocation')
    p.add_argument('--queue',type=Path);p.add_argument('--resume',action='store_true')
    args=p.parse_args();output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    if args.resume:
        config=json.loads((output/'config.json').read_text())
        if args.method and args.method!=config['method']:raise ValueError('Cannot change method during resume')
        selected_gpu=args.gpu or config.get('execution',{}).get('allocated_gpu','cpu')
        if config['method']=='diffusion_ql' and config.get('agent',{}).get('device','cpu').startswith('cuda') and selected_gpu=='cpu':
            raise ValueError('This checkpoint requires the recorded CUDA runtime; specify an allocated --gpu ID')
    else:
        if not args.method or not args.task or not args.dataset:p.error('--method, --task and --dataset are required for a new run')
        overrides=json.loads(args.overrides.read_text()) if args.overrides else {}
        selected_gpu=args.gpu or 'cpu'
        overrides.update(output=str(output),dataset=str(args.dataset.resolve()),execution={'device':'cpu' if selected_gpu=='cpu' else 'cuda','allocated_gpu':selected_gpu})
        if args.method=='diffusion_ql':overrides.setdefault('agent',{})['device']='cpu' if selected_gpu=='cpu' else 'cuda:0'
        resolved=resolve_config(args.method,args.task,args.profile,overrides=overrides,seed=args.seed,source_profile=args.source_profile)
        config=resolved['config'];write_json(output/'resolved_configuration.json',resolved)
    path=output/'requested_config.json';write_json(path,config)
    if args.queue:
        db=connect(args.queue);enqueue(db,config_hash(config),config);db.close()
        print(json.dumps({'status':'queued_not_executed','config':str(path),'queue':str(args.queue),'profile':config['profile']}));return
    interpreter=interpreter_for(config,sys.executable)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='' if selected_gpu=='cpu' else selected_gpu,XLA_PYTHON_CLIENT_PREALLOCATE='false',OMP_NUM_THREADS='2')
    if selected_gpu=='cpu':env['JAX_PLATFORMS']='cpu'
    else:env.pop('JAX_PLATFORMS',None)
    command=[interpreter,'-m','doublemdp.train','--config',str(path)]
    if args.resume:command+=['--resume',str(output/'checkpoint.pkl')]
    write_json(output/'command.json',{'argv':command,'cwd':str(Path(__file__).resolve().parents[1]),'environment':{k:env[k] for k in ('CUDA_VISIBLE_DEVICES','XLA_PYTHON_CLIENT_PREALLOCATE','OMP_NUM_THREADS')},'interpretation':'Declared budget; completion requires protocol evaluation and all required seeds'})
    subprocess.run(command,cwd=Path(__file__).resolve().parents[1],env=env,check=True)


if __name__=='__main__':main()
