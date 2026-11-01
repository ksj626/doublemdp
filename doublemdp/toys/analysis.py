"""Post-hoc support/trajectory diagnostics from saved numeric evidence only."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import logsumexp
from .core import Navigation,Bandit3D
from .reference import controller_reference
from ..data import file_sha256
from ..logging import write_json


def bandit_reference(task,eta=.1,radial_points=2048):
    """Endpoint-KL optimum p_b(a) exp(reward/eta)/Z; not a universal RL target."""
    radius=(np.arange(radial_points)+.5)*task.radius/radial_points
    radial_mass=3*radius**2/task.radius**3*(task.radius/radial_points)
    records=[]
    for context in range(task.contexts):
        actions=task.centers[:,None,:]+np.stack([radius,np.zeros_like(radius),np.zeros_like(radius)],axis=-1)[None]
        rewards=task.reward(actions.reshape(-1,3),context).reshape(8,-1)
        weights=task.weights(context);logits=np.full((8,radial_points),-np.inf)
        supported=weights>0
        logits[supported]=np.log(weights[supported,None])+np.log(radial_mass)[None]+rewards[supported]/eta
        probabilities=np.exp(logits-logsumexp(logits))
        records.append(dict(context=context,eta=eta,mode_mass=probabilities.sum(1).tolist(),expected_reward=float((probabilities*rewards).sum()),log_normalizer=float(logsumexp(logits))))
    return dict(objective='E[reward] - eta KL(policy || analytic behavior); endpoint-only reference',quadrature='uniform midpoint radial integration with 3r^2/R^3 mass',radial_points=radial_points,contexts=records)


def summarize(directory):
    directory=Path(directory);config=json.loads((directory/'config.json').read_text());task_name=config.get('env')
    if task_name not in ('bandit3d','complex_maze2d','navigation3d'):return None
    metadata=json.loads((directory/'dataset.json').read_text());step=int(config['steps'])
    path=directory/'evaluation'/f'step_{step:09d}.trajectories.npz'
    if not path.exists():return None
    result=dict(method=config['method'],training_seed=config['seed'],profile=config['profile'],step=step,
                trajectory_file=str(path),trajectory_sha256=file_sha256(path),dataset_file=config['dataset'],dataset_sha256=file_sha256(config['dataset']),
                purpose='post-hoc diagnostics; no optimizer, simulator transition collection, or model-selection feedback')
    with np.load(path,allow_pickle=False) as tape:
        actions=tape['executed_actions'];raw=tape['raw_actions'];obs=tape['observations'];lengths=tape['lengths'].astype(int)
        result['raw_action_saturation']=float(np.mean(np.abs(raw)>1));result['executed_action_count']=len(actions)
        if task_name=='bandit3d':
            task=Bandit3D(gap=metadata.get('gap',False));contexts=np.argmax(obs,axis=-1)
            distances=np.linalg.norm(actions[:,None,:]-task.centers[None],axis=-1);nearest=distances.argmin(1)
            supported=task.density(actions,contexts)>0;mode=np.where(supported,nearest,-1)
            result['support_departure_fraction']=float(np.mean(~supported));result['support_distance_mean']=float(np.mean(task.support_distance(actions,contexts)))
            result['context_metrics']=[dict(context=c,samples=int(np.sum(contexts==c)),reward_mean=float(np.mean(tape['rewards'][contexts==c])) if np.any(contexts==c) else None,
                mode_mass=[float(np.mean(mode[contexts==c]==m)) if np.any(contexts==c) else None for m in range(-1,8)],mode_order=['outside',*range(8)]) for c in range(task.contexts)]
            result['endpoint_kl_reference']=bandit_reference(task)
        else:
            dimension=2 if task_name=='complex_maze2d' else 3;env=Navigation(dimension,metadata.get('stages',3),gamma=metadata.get('gamma',.99))
            gamma=env.gamma;offsets=tape['episode_offsets'].astype(int);returns=[];tails=[];routes=[]
            for episode,(start,end) in enumerate(zip(offsets[:-1],offsets[1:])):
                returns.append(float(np.sum(tape['rewards'][start:end]*gamma**np.arange(end-start))))
                censored=bool(tape['truncated'][end-1]) and not bool(tape['terminated'][end-1])
                tails.append(float(gamma**(end-start)) if censored else 0.)
                positions=tape['positions'][start:end];choice=[]
                for stage in range(env.stages):
                    crossing=np.flatnonzero(positions[:,0]>.4+3*stage+1.1)
                    coordinate=positions[crossing[0],-1] if len(crossing) else None
                    choice.append('unreached' if coordinate is None else 'short_narrow' if coordinate>.4 else 'long_wide' if coordinate<-.4 else 'dead_end')
                routes.append(choice)
            result.update(discounted_return_mean=float(np.mean(returns)),discounted_return_per_episode=returns,
                          censored_episode_fraction=float(np.mean(np.asarray(tails)>0)),discounted_tail_upper_bound_mean=float(np.mean(tails)),
                          tail_bound_semantics='Sparse navigation has at most one future unit success reward; gamma^T upper bound for unfinished episodes, not zero inferred value',route_choices=routes)
            reference=controller_reference(env,episodes=len(lengths),seed=config.get('evaluation_seed',20261102))
            result['feasible_controller_reference']=reference
            result['return_gap_to_feasible_controller']=reference['mean']['discounted_return']-result['discounted_return_mean']
            with np.load(config['dataset'],allow_pickle=False) as data:
                train=np.concatenate((data['observations'],data['actions']/2),axis=-1)
            rng=np.random.RandomState(int(metadata.get('dataset_seed',0))+17)
            held=rng.choice(len(train),size=min(2048,max(1,len(train)//5)),replace=False)
            keep=np.ones(len(train),bool);keep[held]=False
            if not keep.any():raise ValueError('Support calibration needs separate offline neighbor and probe rows')
            tree=cKDTree(train[keep]);calibration=tree.query(train[held],k=1)[0]
            threshold=float(np.quantile(calibration,.99));query=np.concatenate((obs,actions/2),axis=-1)
            distances=tree.query(query,k=1)[0]
            result['empirical_support']=dict(metric='Euclidean(normalized observed position, executed action / 2)',
                calibration='99th percentile held-out OFFLINE training-row nearest-neighbor distance; no evaluation fitting',
                calibration_rows=len(held),neighbor_rows=int(keep.sum()),threshold=threshold,
                mean_distance=float(distances.mean()),departure_fraction=float(np.mean(distances>threshold)),
                caveat='Finite-sample proximity diagnostic, not exact continuous support or proof of identifiability')
    target=directory/'toy_diagnostics.json';write_json(target,result);return str(target)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--runs',type=Path,nargs='+',required=True)
    args=p.parse_args();outputs=[]
    for root in args.runs:
        for config in root.rglob('config.json'):
            result=summarize(config.parent)
            if result:outputs.append(result)
    print(json.dumps(outputs,indent=2))


if __name__=='__main__':main()
