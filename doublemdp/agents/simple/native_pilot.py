"""Bounded CPU integration of native state policies on immutable HalfCheetah data.

This is an integration runner, not a full-budget paper reproduction launcher.
It saves complete optimizer/RNG/sampler state and delegates simulator evaluation
to the project's isolated legacy bridge.
"""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import pickle
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[3]


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def json_write(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');os.replace(tmp,path)


def load_native_data(path,method,split_seed=20261102):
    import h5py
    with h5py.File(path,'r') as f:
        raw={k:f[k][:] for k in ('observations','actions','rewards','terminals','timeouts')}
    keep=np.flatnonzero(~raw['timeouts'][:-1].astype(bool))
    arrays=dict(observations=raw['observations'][keep].astype(np.float32),
      actions=raw['actions'][keep].astype(np.float32),rewards=raw['rewards'][keep].astype(np.float32),
      masks=1-raw['terminals'][keep].astype(np.float32),next_observations=raw['observations'][keep+1].astype(np.float32),
      next_actions=raw['actions'][keep+1].astype(np.float32))
    boundaries=np.ones(len(keep),bool)
    boundaries[:-1]=(np.linalg.norm(arrays['observations'][1:]-arrays['next_observations'][:-1],axis=-1)>1e-6)|(arrays['masks'][:-1]==0)
    scale=1.;gap=None
    if method in ('iql','dac','idql'):
        # Accumulation order and float32 operations follow each source normalization.
        returns=[];total=0
        for reward,end in zip(arrays['rewards'],boundaries):
            total+=reward
            if end:returns.append(total);total=0
        gap=float(max(returns)-min(returns));scale=1000./gap
        if method=='dac':arrays['rewards']=1000.*arrays['rewards']/gap
        else:
            arrays['rewards']/=gap;arrays['rewards']*=1000.
    if method in ('bc','iql','dac','idql'):arrays['actions']=np.clip(arrays['actions'],-1+1e-5,1-1e-5)
    train=np.arange(len(keep))
    if method=='idql':
        # Current source's95% random training split; pin its formerly implicit split RNG.
        np.random.RandomState(split_seed).shuffle(train);train=train[:int(len(train)*.95)]
    for value in arrays.values():value.flags.writeable=False
    metadata=dict(raw_sha256=digest(path),raw_transitions=len(raw['rewards']),qlearning_transitions=len(keep),
       train_transitions=len(train),raw_timeout_rows_removed=int(raw['timeouts'][:-1].sum()),last_raw_row_removed=True,
       next_observation_rule='original raw i+1; timeout rows dropped; true-terminal bootstrap zero',
       next_action_rule='original raw i+1; terminal values masked',reward_return_gap=gap,reward_scale=scale,
       action_clip_epsilon=1e-5 if method in ('bc','iql','dac','idql') else None,
       normalization_fit='immutable full offline training dataset before source IDQL95/5 split',
       split_seed=split_seed if method=='idql' else None,split_train_fraction=.95 if method=='idql' else 1.)
    h=hashlib.sha256()
    for k,v in sorted(arrays.items()):h.update(k.encode());h.update(v.tobytes())
    h.update(train.tobytes());metadata['processed_sha256']=h.hexdigest()
    return arrays,train,metadata


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method',required=True,choices=['bc','iql','rebrac','dac','diffusion_ql','idql'])
    parser.add_argument('--data',type=Path,default=Path('/home/dmsdmswns/doublemdp_outputs/datasets/d4rl/halfcheetah_medium-v2.hdf5'))
    parser.add_argument('--out',type=Path,required=True);parser.add_argument('--updates',type=int,default=1000)
    parser.add_argument('--seed',type=int,default=0);parser.add_argument('--resume',action='store_true')
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    definition=json.loads((ROOT/f'configs/methods/{args.method}.json').read_text())
    config=definition['agent'];batch_size={'rebrac':1024,'idql':512}.get(args.method,256)
    module,name=definition['entry_point'].split(':');agent_cls=getattr(importlib.import_module(module),name)
    if args.method=='diffusion_ql':
        import torch
        torch.set_num_threads(4)
    arrays,train,data=load_native_data(args.data,args.method)
    identity=dict(method=args.method,task='halfcheetah-medium-v2',profile='native_architecture_integration1000',
       agent=config,updates=args.updates,seed=args.seed,batch_size=batch_size,source=definition['metadata'],data=data,
       selection='final integration budget; not paper selection/reproduction',strict_offline=True)
    identity_hash=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    rng=np.random.RandomState(args.seed);order=train.copy();cursor=0;times=[];elapsed_prior=0.
    if args.method=='dac':rng.shuffle(order)
    checkpoint=args.out/'checkpoint.pkl'
    if args.resume:
        with checkpoint.open('rb') as stream:saved=pickle.load(stream)
        if saved['identity_hash']!=identity_hash:raise ValueError('Resume identity/config/data mismatch.')
        agent=agent_cls.from_state_dict(saved['agent'])
        if agent.counters['updates']>=args.updates:
            print('Requested training budget already complete; preserving evaluation artifacts.');return
        rng.set_state(saved['sampler']['rng']);order=saved['sampler']['order'];cursor=saved['sampler']['cursor'];elapsed_prior=saved['elapsed_seconds'];times=saved['update_seconds']
    else:
        if checkpoint.exists():raise FileExistsError('Existing run requires --resume.')
        agent=agent_cls.create(args.seed,arrays['observations'][:1],arrays['actions'][:1],config)
    json_write(args.out/'config.json',identity);json_write(args.out/'dataset.json',data)
    run=dict(identity_hash=identity_hash,status='running',pid=os.getpid(),command=sys.argv,interpreter=sys.executable,
      device='cpu',training_environment_interactions=0,updates=agent.counters['updates'],required_updates=args.updates,
      evaluation_status='pending',configuration_sha256=digest(args.out/'config.json'),dataset_sha256=data['raw_sha256'])
    json_write(args.out/'run.json',run);start=time.perf_counter()
    def save():
        elapsed=elapsed_prior+time.perf_counter()-start
        saved=dict(identity_hash=identity_hash,agent=agent.state_dict(),sampler=dict(rng=rng.get_state(),order=order,cursor=cursor),elapsed_seconds=elapsed,update_seconds=times)
        with checkpoint.with_suffix('.tmp').open('wb') as stream:pickle.dump(saved,stream,protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(checkpoint.with_suffix('.tmp'),checkpoint)
        run.update(updates=agent.counters['updates'],counters=agent.counters,elapsed_seconds=elapsed,checkpoint_sha256=digest(checkpoint))
        json_write(args.out/'run.json',run)
    try:
        with (args.out/'metrics.jsonl').open('a') as log:
            while agent.counters['updates']<args.updates:
                if args.method=='dac':
                    indexes=order[cursor:cursor+batch_size];cursor+=batch_size
                    if cursor>=len(order):rng.shuffle(order);cursor=0
                else:indexes=train[rng.randint(len(train),size=batch_size)]
                batch={k:v[indexes] for k,v in arrays.items()};begin=time.perf_counter();agent,metrics=agent.update(batch);times.append(time.perf_counter()-begin)
                if not all(np.isfinite(v) for v in metrics.values()):raise FloatingPointError(metrics)
                step=agent.counters['updates']
                if step==1 or step%100==0:
                    log.write(json.dumps(dict(step=step,elapsed_seconds=elapsed_prior+time.perf_counter()-start,**metrics))+'\n');log.flush();print(args.method,step,metrics,flush=True);save()
        run.update(status='trained_evaluation_pending',first_update_seconds=times[0],steady_update_mean_seconds=float(np.mean(times[1:])),steady_update_median_seconds=float(np.median(times[1:])),inference_cost=agent.inference_cost(),native_reproduction_complete=False)
        save()
    except BaseException as error:
        run.update(status='failed',error=repr(error));save();raise


if __name__=='__main__':main()
