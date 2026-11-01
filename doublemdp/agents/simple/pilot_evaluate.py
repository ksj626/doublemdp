"""Fixed-seed genuine legacy evaluation and selected video for bounded pilots."""
import argparse
import importlib
import json
from pathlib import Path
import pickle
import time
import numpy as np
from .native_pilot import ROOT,digest,json_write


def plot_pilot(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    logs=[json.loads(line) for line in (out/'metrics.jsonl').read_text().splitlines()]
    evaluation=json.loads((out/'evaluation.json').read_text());cfg=json.loads((out/'config.json').read_text())
    fig,axes=plt.subplots(1,3,figsize=(11,3))
    for key in ('actor_loss','critic_loss','value_loss','bc_loss'):
        if key in logs[0]:axes[0].plot([x['step'] for x in logs],[x.get(key,float('nan')) for x in logs],label=key)
    axes[0].set(xlabel='Offline optimizer iterations',ylabel='Native loss');axes[0].legend(fontsize=7)
    axes[1].bar(range(len(evaluation['returns'])),evaluation['returns']);axes[1].set(xlabel='Fixed evaluation episode',ylabel='Raw HalfCheetah return')
    axes[2].bar(range(len(evaluation['normalized_scores'])),evaluation['normalized_scores']);axes[2].set(xlabel='Fixed evaluation episode',ylabel='D4RL normalized score ×100')
    fig.suptitle(f"{cfg['method']} · 1,000-update integration only · one training seed");fig.tight_layout();fig.savefig(out/'pilot.png',dpi=150);fig.savefig(out/'pilot.pdf');plt.close(fig)
    (out/'index.html').write_text(f'<!doctype html><meta charset="utf-8"><title>{cfg["method"]} HalfCheetah integration</title><h1>{cfg["method"]} native architecture integration</h1><p>1000 updates, one training seed. Not full paper reproduction. First fixed episode selected before evaluation.</p><img width="1100" src="pilot.png"><br><video width="640" controls src="policy.mp4"></video><p><a href="evaluation.json">Evaluation</a> · <a href="video.json">Video identity</a> · <a href="config.json">Config/provenance</a> · <a href="metrics.jsonl">Training metrics</a> · <a href="trajectory.npz">Real evaluation trajectories</a> · <a href="checkpoint.pkl">Full checkpoint</a> · <a href="run.json">Run status</a></p>')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--episodes',type=int,default=3);parser.add_argument('--seed',type=int,default=20261102)
    parser.add_argument('--regenerate-only',action='store_true');args=parser.parse_args();out=args.out
    if args.regenerate_only:plot_pilot(out);return
    from doublemdp.benchmarks import make_eval_env
    from doublemdp.benchmarks.bridge import normalized_score
    import imageio.v2 as imageio
    config=json.loads((out/'config.json').read_text());run=json.loads((out/'run.json').read_text())
    if run['updates']!=config['updates']:raise ValueError('Training budget incomplete.')
    method=json.loads((ROOT/f'configs/methods/{config["method"]}.json').read_text())
    env=make_eval_env('d4rl:halfcheetah-medium-v2',timeout=120,log_path=out/'evaluation_worker.log')
    module,name=method['entry_point'].split(':');cls=getattr(importlib.import_module(module),name)
    if config['method']=='diffusion_ql':
        import torch
        torch.set_num_threads(4)
    with (out/'checkpoint.pkl').open('rb') as stream:saved=pickle.load(stream)
    agent=cls.from_state_dict(saved['agent']);before=digest(out/'checkpoint.pkl')
    returns=[];scores=[];latencies=[];observations=[];actions=[];rewards=[];episode_ids=[];terminations=[];truncations=[]
    start=time.perf_counter();writer=imageio.get_writer(out/'policy.mp4',fps=10,codec='libx264',quality=7,macro_block_size=16)
    frames=0;interactions=0
    try:
        for ep in range(args.episodes):
            obs,info=env.reset(seed=args.seed+ep);total=0.;done=False;t=0
            while not done:
                if ep==0 and t%2==0:writer.append_data(env.render(width=320,height=240));frames+=1
                begin=time.perf_counter();action=agent.sample_actions(np.asarray(obs,dtype=np.float32)[None],seed=args.seed+100000+interactions)[0]
                latencies.append(time.perf_counter()-begin)
                if not np.isfinite(action).all():raise FloatingPointError('Nonfinite policy evaluation action.')
                nxt,reward,terminated,truncated,info=env.step(action)
                observations.append(obs);actions.append(action);rewards.append(reward);episode_ids.append(ep);terminations.append(terminated);truncations.append(truncated)
                total+=reward;obs=nxt;done=terminated or truncated;t+=1;interactions+=1
            returns.append(float(total));scores.append(normalized_score(env.spec,total));print(config['method'],ep,total,scores[-1],flush=True)
        runtime=env.runtime
    finally:writer.close();env.close()
    if before!=digest(out/'checkpoint.pkl'):raise AssertionError('Evaluation mutated training checkpoint.')
    np.savez_compressed(out/'trajectory.npz',observations=observations,actions=actions,rewards=rewards,episode=episode_ids,terminated=terminations,truncated=truncations)
    evaluation=dict(method=config['method'],task='halfcheetah-medium-v2',returns=returns,normalized_scores=scores,
       mean_return=float(np.mean(returns)),mean_normalized_score=float(np.mean(scores)),episodes=args.episodes,
       evaluation_seeds=[args.seed+i for i in range(args.episodes)],training_seed=config['seed'],training_environment_interactions=0,
       evaluation_interactions=interactions,policy_updates_during_evaluation=0,elapsed_seconds=time.perf_counter()-start,
       first_inference_seconds=latencies[0],steady_inference_mean_seconds=float(np.mean(latencies[1:])),
       inference_cost=agent.inference_cost(),checkpoint_sha256=before,config_sha256=digest(out/'config.json'),
       dataset_sha256=config['data']['raw_sha256'],runtime=runtime,
       training_seed_uncertainty=None,uncertainty_reason='One training seed; three episodes are not three independently trained policies.',
       success=None,success_reason='HalfCheetah continuous-return task has no official binary success annotation.',
       reproduction_complete=False,profile=config['profile'])
    json_write(out/'evaluation.json',evaluation)
    video=dict(path=str(out/'policy.mp4'),sha256=digest(out/'policy.mp4'),selection_rule='first fixed held-out episode; training seed0 preregistered, no score selection',
       method=config['method'],checkpoint_sha256=before,config_sha256=digest(out/'config.json'),dataset_sha256=config['data']['raw_sha256'],
       training_seed=0,evaluation_seed=args.seed,raw_return=returns[0],normalized_score=scores[0],horizon=int(sum(np.asarray(episode_ids)==0)),
       action_rule=method['metadata']['source_variant'],inference_cost=agent.inference_cost(),camera='simulator default tracking camera',
       frame_size=[320,240],fps=10,render_every_environment_steps=2,frames=frames,simulator=runtime,learned_policy=True,demonstration=False)
    json_write(out/'video.json',video);run.update(status='complete_integration',evaluation_status='complete',evaluation=evaluation,video=str(out/'policy.mp4'))
    json_write(out/'run.json',run);plot_pilot(out)


if __name__=='__main__':main()
