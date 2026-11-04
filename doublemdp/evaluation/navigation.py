"""Exact vectorized new-toy dynamics with a declared fixed-batch evaluation RNG."""
from pathlib import Path
import time
import numpy as np
from doublemdp.registry import RQL_METHODS


def evaluate_navigation(agent,config,metadata,env,seed,step):
    from doublemdp.evaluate import policy_actions,_observation_transform,_action_transform,_finish_evaluation
    count=int(config.get('eval_episodes',100))
    if count<1:raise ValueError('Evaluation requires at least one episode')
    start=time.perf_counter();rng=np.random.RandomState(seed);positions=[]
    for episode in range(count):env.reset(seed=seed+episode);positions.append(env.position.copy())
    positions=np.asarray(positions);active=np.ones(count,bool);returns=np.zeros(count);collisions=np.zeros(count);distance=np.zeros(count);dead=np.zeros(count);success=np.zeros(count);lengths=np.zeros(count,int)
    tapes=[{key:[] for key in ('observations','next_observations','positions','next_positions','normalized_actions','raw_actions','executed_actions','rewards','terminated','truncated')} for _ in range(count)]
    initial=positions.copy();times=[];calls=0;network_batches=0;discarded=0;queue=None;cursor=0;saturations=[]
    for time_index in range(env.horizon):
        observations=env.observe(positions)
        if config['method'] in RQL_METHODS and not getattr(agent,'chunk_port',False) or queue is None or cursor==0:
            before=time.perf_counter();sampled=policy_actions(agent,_observation_transform(observations,metadata),config['method'],int(rng.randint(2**31-1)))
            duration=time.perf_counter()-before;times.append(duration if not times else duration/count);calls+=count;network_batches+=1;discarded+=int((~active).sum())
            if queue is None or cursor==0:queue=sampled
        normalized=queue[:,cursor].copy();raw=_action_transform(normalized,metadata);actions=np.clip(raw,env.action_space.low,env.action_space.high);cursor=(cursor+1)%queue.shape[1]
        nxt,sparse,dense,terminal,collision=env.transition(positions,actions)
        reward=dense if env.reward_mode=='dense' else sparse
        trunc=(time_index+1>=env.horizon)&~terminal
        movement=np.linalg.norm(nxt-positions,axis=-1)
        dead_now=np.linalg.norm(nxt[:,None]-np.asarray(env.dead_ends)[None],axis=-1).min(-1)<.25
        next_obs=env.observe(nxt)
        for i in np.flatnonzero(active):
            values={'observations':observations[i],'next_observations':next_obs[i],'positions':positions[i].copy(),'next_positions':nxt[i].copy(),
                'normalized_actions':normalized[i],'raw_actions':raw[i],'executed_actions':actions[i],'rewards':float(reward[i]),'terminated':bool(terminal[i]),'truncated':bool(trunc[i])}
            for key,value in values.items():tapes[i][key].append(value)
            saturations.append(float(np.mean(raw[i]!=actions[i])))
        returns+=reward*active;collisions+=collision*active;distance+=movement*active;dead=np.maximum(dead,dead_now*active);success=np.maximum(success,terminal*active);lengths+=active
        positions=np.where(active[:,None],nxt,positions);active&=~(terminal|trunc)
        if not active.any():break
    saved={}
    for i,tape in enumerate(tapes):
        saved[f'episode_{i}']=np.concatenate([env.observe(initial[i])[None],np.asarray(tape['next_observations'])])
        saved[f'physical_{i}']=np.concatenate([initial[i,None],np.asarray(tape['next_positions'])])
    data={key:np.concatenate([np.asarray(tape[key]) for tape in tapes]) for key in tapes[0]}
    failures=np.flatnonzero(success<1);first_failure=int(failures[0]) if len(failures) else None;videos=[]
    record=bool(config.get('record_video',bool(config.get('output')) and step>=config.get('steps',step)))
    if record:
        import imageio.v2 as imageio
        directory=Path(config['output'])/'evaluation';directory.mkdir(parents=True,exist_ok=True)
        selected = {0} | ({first_failure} if first_failure is not None and config.get('video_selection') != 'first_episode' else set())
        for i in sorted(selected):
            trajectory=saved[f'physical_{i}'];path=directory/f'step_{int(step):09d}_episode{i}.mp4';frames=0
            with imageio.get_writer(path,fps=config.get('video_fps',20),codec='libx264',macro_block_size=1) as writer:
                indices=sorted(set(range(0,len(trajectory),max(1,int(config.get('video_stride',2)))))|{len(trajectory)-1})
                for index in indices:
                    env.position=trajectory[index].copy();env.steps=index
                    writer.append_data(env.render(trajectory=trajectory[:index+1],size=config.get('video_size',384)));frames+=1
            videos.append((path,i,frames))
    data.update(returns=returns.tolist(),successes=success.tolist(),collisions=collisions.tolist(),lengths=lengths.tolist(),path_lengths=distance.tolist(),dead_ends=dead.tolist(),
        episode_ids=np.repeat(np.arange(count),lengths),saved=saved,sample_seconds=times,policy_calls=calls,action_saturation=saturations,selected_videos=videos,first_failure=first_failure,
        elapsed_seconds=time.perf_counter()-start,extra_metrics={'vectorized_network_batches':float(network_batches),'masked_terminal_state_samples':float(discarded)},
        rng_protocol='new toys: fixed batch of all held-out initial states; one independent action key per vector step; masked terminal policy draws counted',
        video_rendering='actual recorded transition states rendered with fixed camera after evaluation; no dynamics replay or extra environment steps')
    return _finish_evaluation(agent,config,metadata,env,seed,step,data)
