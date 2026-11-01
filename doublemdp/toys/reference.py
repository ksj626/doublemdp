"""Resolution-refined geometric planning references, never optimizer inputs.

The grid solver minimizes discretized path length, not the continuous stochastic
control objective. Every edge and simplified segment is collision checked.
"""
from itertools import product
from pathlib import Path
import argparse
import json
import numpy as np
from .core import Navigation, covered_segments


def grid_plan(env,resolution):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    axes=[np.arange(low,high+resolution/2,resolution) for low,high in env.bounds.T]
    shape=tuple(map(len,axes));count=int(np.prod(shape));valid=np.zeros(count,bool)
    # Bound collision-test temporary memory independently of grid resolution.
    for first in range(0,count,20000):
        idx=np.arange(first,min(first+20000,count));coords=np.column_stack(np.unravel_index(idx,shape))
        points=np.column_stack([axis[coords[:,i]] for i,axis in enumerate(axes)])
        valid[idx]=env.valid(points)
    flat=np.flatnonzero(valid);coords=np.column_stack(np.unravel_index(flat,shape))
    points=np.column_stack([axis[coords[:,i]] for i,axis in enumerate(axes)])
    lookup=np.full(count,-1,np.int64);lookup[flat]=np.arange(len(flat))
    rows=[];cols=[];cost=[]
    for offset in product((-1,0,1),repeat=env.dimension):
        if not any(offset) or next(v for v in offset if v)!=1:continue
        target=coords+offset;inside=((target>=0)&(target<shape)).all(1)
        ids=np.flatnonzero(inside);neighbors=lookup[np.ravel_multi_index(target[inside].T,shape)]
        ids,neighbors=ids[neighbors>=0],neighbors[neighbors>=0]
        safe=covered_segments(points[ids],points[neighbors],env.boxes)
        ids,neighbors=ids[safe],neighbors[safe]
        rows.extend((ids,neighbors));cols.extend((neighbors,ids))
        distance=np.full(len(ids),np.linalg.norm(offset)*resolution);cost.extend((distance,distance))
    n=len(points);start,goal=n,n+1
    for index,state in ((start,env.start),(goal,env.goal)):
        distance=np.linalg.norm(points-state,axis=1)
        ids=np.flatnonzero(distance<=resolution*np.sqrt(env.dimension)*2)
        ids=ids[covered_segments(np.broadcast_to(state,(len(ids),env.dimension)),points[ids],env.boxes)]
        rows.extend((np.full(len(ids),index),ids));cols.extend((ids,np.full(len(ids),index)))
        cost.extend((distance[ids],distance[ids]))
    graph=coo_matrix((np.concatenate(cost),(np.concatenate(rows),np.concatenate(cols))),shape=(n+2,n+2)).tocsr()
    lengths,previous=dijkstra(graph,directed=False,indices=start,return_predecessors=True)
    if not np.isfinite(lengths[goal]):raise ValueError(f'Grid resolution {resolution} disconnected; refine the reference')
    nodes=[goal]
    while nodes[-1]!=start:nodes.append(int(previous[nodes[-1]]))
    allpoints=np.vstack((points,env.start,env.goal));path=allpoints[np.asarray(nodes[::-1])]
    # Greedy visibility simplification improves feasible execution without
    # relabeling this discretized path as an exact continuous optimum.
    reduced=[path[0]];cursor=0
    while cursor<len(path)-1:
        candidates=np.arange(cursor+1,len(path));safe=covered_segments(np.broadcast_to(path[cursor],path[candidates].shape),path[candidates],env.boxes)
        cursor=int(candidates[np.flatnonzero(safe)[-1]]);reduced.append(path[cursor])
    reduced=np.asarray(reduced)
    return dict(resolution=resolution,valid_grid_nodes=n,undirected_edges=int(graph.nnz//2),
                grid_path_length=float(lengths[goal]),feasible_simplified_path_length=float(np.linalg.norm(np.diff(reduced,axis=0),axis=1).sum()),
                points=reduced.tolist(),semantics='discretized shortest geometric path; feasible visibility simplification; not exact continuous optimum')


def controller_reference(env,points=None,episodes=100,seed=20261102):
    exact_waypoints=points is not None
    points=env.waypoints() if points is None else np.asarray(points)
    records=[]
    for episode in range(episodes):
        env.reset(seed=seed+episode);index=0;ret=0.;collisions=0;length=0.
        for t in range(env.horizon):
            if exact_waypoints:
                while index<len(points)-1 and np.linalg.norm(env.position-points[index])<1e-10:index+=1
                action=np.clip((points[index]-env.position)/env.action_scale,-1,1)
            else:action,index=env.controller(env.position,points,index)
            _,reward,terminated,truncated,info=env.step(action)
            ret+=env.gamma**t*reward;collisions+=int(info['collision']);length+=info['path_length']
            if terminated or truncated:break
        records.append(dict(success=int(terminated),discounted_return=ret,steps=t+1,path_length=length,collisions=collisions))
    return dict(episodes=episodes,evaluation_seed=seed,mean={k:float(np.mean([r[k] for r in records])) for k in records[0]},episodes_data=records,
                semantics='feasible geometry-aware controller; evaluation-only reference, not an offline learner')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--stages',type=int,default=3);parser.add_argument('--resolutions',type=float,nargs='+',default=[.12,.08,.04])
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    result={}
    for dimension in (2,3):
        env=Navigation(dimension=dimension,stages=args.stages)
        plans=[grid_plan(env,resolution) for resolution in args.resolutions]
        result[str(dimension)]=dict(map_id=env.map_id,plans=plans,controller=controller_reference(env),
                                   refined_plan_controller=controller_reference(env,plans[-1]['points']))
        (args.output/'planning_reference.json').write_text(json.dumps(result,indent=2)+'\n')
        print(dimension,[(p['resolution'],p['feasible_simplified_path_length']) for p in plans],flush=True)


if __name__=='__main__':main()
