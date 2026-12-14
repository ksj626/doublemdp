"""Evaluation-only reward queries, environment rollouts and checkpoint loading."""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import numpy as np
from doublemdp.logging import load_checkpoint, write_json
from doublemdp.registry import RQL_METHODS

EVALUATION_RNG_PROTOCOL='isolated_all_domains_v2'


def _rng_state(rng):
    import copy
    if rng is None:return None
    return copy.deepcopy(rng.bit_generator.state if hasattr(rng,'bit_generator') else rng.get_state())


def _set_rng_state(rng,state):
    import copy
    if hasattr(rng,'bit_generator'):rng.bit_generator.state=copy.deepcopy(state)
    else:rng.set_state(state)


def _isolated_evaluation_rng(env,seed,reset_rng_state=None):
    """Scope simulator RNG domains, including isolated runtime workers."""
    from contextlib import contextmanager
    import random
    @contextmanager
    def context():
        numpy_state=np.random.get_state();python_state=random.getstate()
        space=getattr(env,'action_space',None);space_rng=getattr(space,'_np_random',None)
        space_state=_rng_state(space_rng);remote_token=None
        begin=getattr(env,'begin_evaluation_rng',None);end=getattr(env,'end_evaluation_rng',None)
        try:
            if reset_rng_state is not None and callable(begin):raise ValueError('Saved reset RNG replay requires an explicit remote worker snapshot; parent-only state is insufficient')
            np.random.seed(int(seed));random.seed(int(seed))
            if callable(getattr(space,'seed',None)):space.seed(int(seed))
            if callable(begin):remote_token=begin(int(seed))
            if reset_rng_state is not None:
                np.random.set_state(reset_rng_state['global_numpy_rng'])
                random.setstate(reset_rng_state['python_rng'])
                if reset_rng_state.get('action_space_rng') is not None:
                    _set_rng_state(space.np_random,reset_rng_state['action_space_rng'])
            yield
        finally:
            try:
                if remote_token is not None and callable(end):end(remote_token)
            finally:
                np.random.set_state(numpy_state);random.setstate(python_state)
                if space is not None and hasattr(space,'_np_random'):
                    space._np_random=space_rng
                    if space_rng is not None:_set_rng_state(space_rng,space_state)
    return context()


def _batch_observation(observations):
    if isinstance(observations,dict):
        from doublemdp.benchmarks import policy_observation
        observations=policy_observation(observations)
        if not isinstance(observations,dict):return np.atleast_2d(observations)
        unbatched=np.asarray(observations['pixels']).ndim==3
        return {key:np.asarray(value)[None] if unbatched else np.asarray(value) for key,value in observations.items()}
    return np.atleast_2d(observations)


def policy_actions(agent, observations, method, seed=0, *, single_candidate=False):
    """Return actual deployed actions as [batch, executed chunk, action dim]."""
    obs=_batch_observation(observations)
    if getattr(agent, 'chunk_port', False):
        return np.asarray(agent.sample_actions(obs, seed=int(seed), **({'num_samples': 1} if single_candidate else {})))
    if method in RQL_METHODS and not getattr(agent,'image_port',False):
        import jax
        import jax.numpy as jnp
        if isinstance(obs,dict):raise ValueError('RQL image inputs require the explicit image-port checkpoint')
        keys=jax.random.split(jax.random.PRNGKey(int(seed)),len(obs))
        # Keep the historical single-state RNG convention exactly.
        if len(obs)==1:return np.asarray(agent.sample_actions(obs[0],seed=jax.random.PRNGKey(int(seed))))[None]
        return np.asarray(jax.vmap(lambda o,k:agent.sample_actions(o,seed=k))(jnp.asarray(obs),keys))
    options={}
    if single_candidate:
        if method not in ('bdpo','idql','dac','diffusion_ql','bc','iql','rebrac','fql','qflow'):
            raise ValueError('This method has no audited single-candidate override; preserve its deployment policy')
        options['num_samples']=1
    actions=np.asarray(agent.sample_actions(obs,seed=int(seed),**options))
    if actions.ndim==1:actions=actions[None,None]
    elif actions.ndim==2:actions=actions[:,None]
    if actions.ndim!=3:raise ValueError('Policy output must be action vectors or explicit action chunks')
    return actions


def inference_cost(agent,method):
    if hasattr(agent,'inference_cost'):return agent.inference_cost()
    if method in RQL_METHODS:
        cfg=agent.config
        return dict(candidate_count=1,actor_calls=cfg['flow_steps'],nfe=cfg['flow_steps'],critic_evaluations=0,action_chunk_length=cfg['h'])
    if method=='bdpo':
        count=1 if agent._is_pretraining else agent.eval_num_samples
        steps=agent.cfg.diffusion.steps
        return dict(candidate_count=count,actor_calls=steps,nfe=count*steps,critic_evaluations=0 if agent._is_pretraining or agent.cfg.temperature is None else count,critic_ensemble_size=agent.cfg.critic.ensemble_size)
    return {'candidate_count':None,'nfe':None,'reason':'method does not expose an audited cost model'}


def _observation_transform(observation,metadata):
    stats=metadata.get('observation_normalization')
    if not stats:return observation
    if isinstance(observation,dict):
        result=dict(observation)
        if 'state' in result:result['state']=(result['state']-np.asarray(stats['mean']))/np.asarray(stats['std'])
        return result
    return (np.asarray(observation)-np.asarray(stats['mean']))/np.asarray(stats['std'])


def _action_transform(actions,metadata):
    stats=metadata.get('action_normalization')
    return np.asarray(actions) if not stats else np.asarray(actions)*np.asarray(stats['std'])+np.asarray(stats['mean'])


def _make_evaluation_env(config,metadata):
    spec_id=config.get('data',{}).get('id') or metadata.get('spec_id')
    if spec_id:
        from doublemdp.benchmarks import make_eval_env,resolve
        spec=resolve(spec_id);options=dict(config.get('evaluation_env_options',{}))
        def frozen_option(name,value):
            if name in options:
                observed=np.asarray(options[name]);expected=np.asarray(value)
                if name in ('camera_heights','camera_widths'):observed=np.broadcast_to(observed,expected.shape)
                if name=='dataset_path':observed=np.asarray(str(Path(str(observed)).resolve()));expected=np.asarray(str(Path(str(expected)).resolve()))
                if not np.array_equal(observed,expected):
                    raise ValueError(f'Evaluation {name} conflicts with frozen training observations/protocol')
            options[name]=value
        if spec['benchmark']=='robomimic':
            if 'frame_stack' in options:frozen_option('frame_stack',1)
            frozen_option('dataset_path',metadata.get('path',config.get('dataset')))
            frozen_option('action_key',metadata.get('action_key',config.get('data_options',{}).get('action_key','actions')))
            keys=metadata.get('observation_keys',config.get('data_options',{}).get('observation_keys',spec['observation_keys']))
            frozen_option('observation_keys',keys)
            if metadata.get('demos') is not None:frozen_option('training_demos',metadata['demos'])
            if spec['modality']=='image':
                cameras=[key[:-6] for key in keys if key.endswith('_image')]
                if cameras:
                    frozen_option('camera_names',cameras)
                    saved=metadata.get('env_args',{}).get('env_kwargs',{})
                    names=saved.get('camera_names',cameras)
                    names=[names] if isinstance(names,str) else names
                    for key in ('camera_heights','camera_widths'):
                        if key not in saved:continue
                        sizes=np.broadcast_to(np.asarray(saved[key]),(len(names),))
                        if all(camera in names for camera in cameras):
                            frozen_option(key,[int(sizes[names.index(camera)]) for camera in cameras])
        if spec['benchmark']=='ogbench':
            frozen_option('frame_stack',metadata.get('frame_stack',config.get('data_options',{}).get('frame_stack',1)))
            frozen_option('protocol_version',metadata.get('version',config.get('data_options',{}).get('protocol_version',config.get('protocol',{}).get('benchmark_version',config.get('benchmark_protocol',{}).get('ogbench_version','1.2.0')))))
        return make_eval_env(spec,**options)
    name=metadata.get('kind',config.get('env'))
    if name in ('bandit3d','complex_maze2d','navigation3d'):
        from doublemdp.toys.core import make_toy
        return make_toy(name,stages=metadata.get('stages',3),horizon=config.get('eval_horizon',500),gamma=metadata.get('gamma',.99),reward=config.get('reward','sparse'),gap=metadata.get('gap',False))
    from doublemdp.envs import make_env
    return make_env(config['env'],**({'reward':'sparse'} if config['env']=='maze' else {}))


def _mc_se(values):
    return float(np.std(values,ddof=1)/np.sqrt(len(values))) if len(values)>1 else 0.


def _render_frame(env,config,positions):
    if hasattr(env,'physical') and hasattr(env,'boxes'):
        return env.render(trajectory=np.asarray(positions),size=config.get('video_size',384))
    if type(env).__name__=='Bandit3D':return env.render(size=config.get('video_size',384))
    try:return env.render(width=config.get('video_width',640),height=config.get('video_height',480))
    except TypeError:return env.render()


def evaluate_bandit(agent, config, metadata, seed=1729):
    from doublemdp.toy import Bandit
    bandit = Bandit(gap=metadata.get("gap", False))
    count = config.get("eval_samples", 2048)
    context = np.arange(count) % bandit.contexts
    obs = np.eye(bandit.contexts, dtype=np.float32)[context]
    start = time.perf_counter()
    policy_actions(agent, obs, config["method"], seed)
    warmup_latency = time.perf_counter()-start
    start = time.perf_counter()
    actions = policy_actions(agent, obs, config["method"], seed)[:, 0]
    latency = (time.perf_counter()-start) / count
    reward = bandit.reward(actions, context)
    modes = np.argmin(np.linalg.norm(actions[:,None]-bandit.centers,axis=-1),axis=-1)
    result = {"reward_mean":float(reward.mean()), "reward_mc_se":float(reward.std(ddof=1)/np.sqrt(count)),
              "support_violation":float(np.mean(bandit.density(actions)==0)), "sample_latency_seconds":latency,
              "sampling_warmup_seconds":warmup_latency}
    result.update({f"mode_mass_{i}":float(np.mean(modes==i)) for i in range(8)})
    for c in range(bandit.contexts):
        selected = context == c
        result[f"context_{c}_reward_mean"] = float(reward[selected].mean())
        result[f"context_{c}_support_violation"] = float(np.mean(bandit.density(actions[selected]) == 0))
        result[f"context_{c}_highest_reward_mode_mass"] = float(np.mean(modes[selected] == (7+c) % 8))
    # Endpoint KL optimum is explicitly an objective-specific diagnostic, never
    # asserted to be RQL's target or the path-regularized BDPO optimum.
    if config["method"] == "bdpo":
        eta = agent.config_dict["critic"]["eta"]
        distances=[]
        for c in range(bandit.contexts):
            ref=bandit.reference_grid(c, eta, resolution=41)
            axis=ref["axis"]
            edges=np.r_[axis-.025,axis[-1]+.025]
            hist,_,_=np.histogram2d(actions[context==c,1],actions[context==c,0], bins=(edges,edges))
            # Include out-of-grid mass as an extra bin, not renormalized away.
            p=np.r_[hist.ravel(),np.sum(context==c)-hist.sum()]/np.sum(context==c)
            q=np.r_[ref["reference_mass"].ravel(),0.]
            m=(p+q)/2
            def kl(a,b):
                mask=a>0
                return np.sum(a[mask]*np.log(a[mask]/b[mask]))
            distances.append(.5*(kl(p,m)+kl(q,m)))
        result["endpoint_kl_reference_js_diagnostic"] = float(np.mean(distances))
    return result


def evaluate_rollouts(agent, config, env, seed=20261102, episodes=None, *, save_path=None, metadata=None, step=0, action_rng_state=None, reset_rng_state=None, rng_state_sink=None):
    """Deterministic held-out v2 evaluation without contaminating caller RNGs.

    This explicitly corrects historical harness seed-only behavior: simulator
    global NumPy/Python and action-space RNGs are independently scoped too.
    """
    options=dict(environment_reset_seed=int(seed),global_numpy_seed=int(seed),python_seed=int(seed),action_space_seed=int(seed),
                 private_action_rng='saved episode-start state' if action_rng_state is not None else 'independent NumPy RandomState from evaluation seed',
                 reset_domains='saved episode-start states' if reset_rng_state is not None else 'seeded at evaluation boundary',
                 subprocess_domains='same scoped NumPy/Python/action-space protocol when runtime bridge is present')
    declared={**config,'_evaluation_rng_options':options}
    with _isolated_evaluation_rng(env,seed,reset_rng_state):
        result=_evaluate_rollouts_impl(agent,declared,env,seed,episodes,save_path=save_path,metadata=metadata,step=step,action_rng_state=action_rng_state)
        if rng_state_sink is not None:
            import random
            rng_state_sink(dict(global_numpy_rng=np.random.get_state(),python_rng=random.getstate(),action_space_rng=_rng_state(getattr(env.action_space,'_np_random',None))))
        return result


def _evaluate_rollouts_impl(agent, config, env, seed=20261102, episodes=None, *, save_path=None, metadata=None, step=0, action_rng_state=None):
    """Independent held-out rollouts; the first fixed episode is preregistered video."""
    metadata=metadata or {};episodes=int(episodes if episodes is not None else config.get('eval_episodes',100))
    if episodes<1:raise ValueError('Evaluation requires at least one episode')
    rng=np.random.RandomState(seed);returns=[];successes=[];collisions=[];lengths=[];paths=[];dead_ends=[]
    if action_rng_state is not None:rng.set_state(action_rng_state)
    normalized_actions=[];raw_actions=[];executed_actions=[];episode_ids=[];saved={};first_shortcut=[];first_detour=[]
    observation_rows=[];next_observation_rows=[];position_rows=[];next_position_rows=[];reward_rows=[];terminated_rows=[];truncated_rows=[]
    policy_calls=0;sample_seconds=[];action_saturation=[];total_start=time.perf_counter();video_frames=0
    record=bool(config.get('record_video',bool(config.get('output')) and step>=config.get('steps',step)));writer=None
    selected_videos=[];first_failure=None;episode_success_known=False
    output=Path(config.get('output','.'))
    video_path=output/'evaluation'/f'step_{int(step):09d}_episode0.mp4'
    stride=max(1,int(config.get('video_stride',2)));video_error=None
    if record:
        import imageio.v2 as imageio
        video_path.parent.mkdir(parents=True,exist_ok=True)
    try:
        for episode in range(episodes):
            obs,info=env.reset(seed=int(seed)+episode);ret=success=collision=distance=dead=0.;length=0;queue=[];trajectory=[];positions=[]
            episode_success_known=False
            if record and (episode==0 or config.get('video_selection') != 'first_episode' and first_failure is None and bool(successes) and successes[0] is not None):
                video_path=output/'evaluation'/f'step_{int(step):09d}_episode{episode}.mp4'
                writer=imageio.get_writer(video_path,fps=config.get('video_fps',20),codec='libx264',macro_block_size=1);video_frames=0
            if not isinstance(obs,dict):trajectory.append(np.asarray(obs).copy())
            if hasattr(env,'position'):positions.append(np.asarray(env.position).copy())
            if writer is not None:writer.append_data(_render_frame(env,config,positions));video_frames+=1
            while True:
                # Native RQL wrapper draws each step, even with queued actions.
                if config['method'] in RQL_METHODS and not getattr(agent,'chunk_port',False) or not queue:
                    before=time.perf_counter();chunk=policy_actions(agent,_observation_transform(obs,metadata),config['method'],int(rng.randint(2**31-1)))[0]
                    sample_seconds.append(time.perf_counter()-before);policy_calls+=1
                    if not queue:queue.extend(chunk)
                normalized=np.asarray(queue.pop(0)).copy()
                raw=_action_transform(normalized,metadata)
                low=np.asarray(env.action_space.low);high=np.asarray(env.action_space.high)
                action=np.clip(raw,low,high)
                if not isinstance(obs,dict):observation_rows.append(np.asarray(obs).copy())
                if hasattr(env,"position"):position_rows.append(np.asarray(env.position).copy())
                obs,reward,term,trunc,info=env.step(action)
                reward_rows.append(float(reward));terminated_rows.append(bool(term));truncated_rows.append(bool(trunc))
                if not isinstance(obs,dict):next_observation_rows.append(np.asarray(obs).copy())
                if hasattr(env,"position"):next_position_rows.append(np.asarray(env.position).copy())
                if not isinstance(obs,dict):trajectory.append(np.asarray(obs).copy())
                if hasattr(env,'position'):positions.append(np.asarray(env.position).copy())
                normalized_actions.append(normalized);raw_actions.append(raw.copy());executed_actions.append(action.copy());episode_ids.append(episode)
                action_saturation.append(float(np.mean(raw!=action)))
                episode_success_known|='success' in info
                ret+=float(reward);success=max(success,float(info.get('success',0.)));collision+=float(info.get('collision',0.));distance+=float(info.get('path_length',0.));dead=max(dead,float(info.get('dead_end',0.)));length+=1
                if writer is not None and (length%stride==0 or term or trunc):writer.append_data(_render_frame(env,config,positions));video_frames+=1
                if term or trunc:break
                if config.get('evaluation_safety_horizon') and length>=config['evaluation_safety_horizon']:
                    raise RuntimeError('Environment failed to end within explicitly configured evaluation safety horizon')
            if writer is not None:
                writer.close();writer=None
                if episode==0 or episode_success_known and success<1:
                    selected_videos.append((video_path,episode,video_frames))
                else:video_path.unlink()
            if episode_success_known and success<1 and first_failure is None:first_failure=episode
            returns.append(ret);successes.append(success if episode_success_known else None);collisions.append(collision);lengths.append(length);paths.append(distance);dead_ends.append(dead)
            if trajectory:saved[f'episode_{episode}']=np.asarray(trajectory)
            if positions:saved[f'physical_{episode}']=np.asarray(positions)
            if config.get('env')=='maze' and trajectory:
                array=np.asarray(trajectory);crossed=array[:,0]>.48;y=array[np.flatnonzero(crossed)[0],1] if crossed.any() else np.nan
                first_shortcut.append(.36<y<.46);first_detour.append(y>.78)
    finally:
        if writer is not None:writer.close()
    data=dict(returns=returns,successes=successes,collisions=collisions,lengths=lengths,path_lengths=paths,dead_ends=dead_ends,
        normalized_actions=normalized_actions,raw_actions=raw_actions,executed_actions=executed_actions,episode_ids=episode_ids,saved=saved,observations=observation_rows,next_observations=next_observation_rows,
        positions=position_rows,next_positions=next_position_rows,rewards=reward_rows,terminated=terminated_rows,truncated=truncated_rows,
        policy_calls=policy_calls,sample_seconds=sample_seconds,action_saturation=action_saturation,selected_videos=selected_videos,first_failure=first_failure,
        first_shortcut=first_shortcut,first_detour=first_detour,elapsed_seconds=time.perf_counter()-total_start)
    data['rng_protocol']=EVALUATION_RNG_PROTOCOL
    data['rng_options']=config['_evaluation_rng_options']
    return _finish_evaluation(agent,config,metadata,env,seed,step,data,save_path)


def _finish_evaluation(agent,config,metadata,env,seed,step,data,save_path=None):
    returns=data['returns'];successes=data['successes'];lengths=data['lengths'];times=data['sample_seconds']
    result={'return_mean':float(np.mean(returns)),'return_mc_se':_mc_se(returns),
        'collisions_mean':float(np.mean(data['collisions'])),'episode_length_mean':float(np.mean(lengths)),
        'eval_interactions':float(sum(lengths)),'path_length_mean':float(np.mean(data['path_lengths'])),
        'dead_end_rate':float(np.mean(data['dead_ends'])),'action_saturation':float(np.mean(data['action_saturation'])),
        'policy_calls':float(data['policy_calls']),'sample_latency_seconds':float(np.mean(times[1:])) if len(times)>1 else float(times[0]),
        'sampling_warmup_seconds':float(times[0]),'evaluation_wall_seconds':data['elapsed_seconds']}
    result.update(data.get('extra_metrics',{}))
    if all(value is not None for value in successes):result['success']=float(np.mean(successes))
    if data.get('first_shortcut'):result.update(shortcut_first_crossing=float(np.mean(data['first_shortcut'])),detour_first_crossing=float(np.mean(data['first_detour'])))
    scores=None;spec_id=config.get('data',{}).get('id') or metadata.get('spec_id')
    if spec_id and spec_id.startswith('d4rl:'):
        from doublemdp.benchmarks.bridge import normalized_score
        scores=[normalized_score(spec_id,value) for value in returns]
        if all(value is not None for value in scores):result.update(normalized_score_mean=float(np.mean(scores)),normalized_score_mc_se=_mc_se(scores))
    from doublemdp.benchmarks.inventory import sha256
    output=Path(config.get('output','.'))
    checkpoint=Path(config.get('checkpoint_reference',output/'checkpoint.pkl'));config_file=Path(config.get('config_reference',output/'config.json'))
    checkpoint_identity=config.get('_loaded_checkpoint_identity')
    checkpoint_sha256=checkpoint_identity['sha256'] if checkpoint_identity else sha256(checkpoint) if checkpoint.exists() else None
    artifact={'method':config['method'],'step':int(step),'evaluation_seed':int(seed),'episode_seeds':[int(seed)+i for i in range(len(returns))],
        'checkpoint_path':str(checkpoint),'checkpoint_sha256':checkpoint_sha256,'config_path':str(config_file),'config_sha256':sha256(config_file) if config_file.exists() else None,
        'training_seed':config.get('seed'),'episodes':len(returns),'returns':returns,'successes':successes,'lengths':lengths,'normalized_scores':scores,
        'inference_cost_per_policy_call':inference_cost(agent,config['method']),'policy_calls_unit':'individual state samplers, including masked terminal states in fixed-batch toy evaluation',
        'evaluation_interactions':sum(lengths),'training_interactions':0,'evaluation_rng_protocol':data.get('rng_protocol','legacy_seed_only_v1'),
        'evaluation_rng_options':data.get('rng_options'),
        'dataset_identity':metadata.get('sha256',metadata.get('source',{}).get('sha256')),'spec_id':spec_id,'runtime':getattr(env,'runtime',None),
        'raw_action_semantics':'deployed policy output after action inverse normalization, before environment clipping; internal sampler clipping remains native',
        'normalized_action_semantics':'deployed policy action before the frozen action inverse; includes native internal sampler transforms/clipping, not unbounded generation latents',
        'action_normalization':metadata.get('action_normalization'),
        'metrics':result,'checkpoint_selection':config.get('checkpoint_selection','fixed configured training step'),
        'success_metric_reason':None if all(value is not None for value in successes) else 'Environment does not expose an official success event; raw return and official normalized score remain separate',
        'observations_saved':bool(len(data['observations'])),'image_observations_saved':False}
    output=Path(config.get('output','.'));trajectory_path=None
    if save_path or config.get('output'):
        trajectory_path=Path(save_path) if save_path else output/'evaluation'/f'step_{int(step):09d}.trajectories.npz';trajectory_path.parent.mkdir(parents=True,exist_ok=True)
        arrays={key:np.asarray(data[key]) for key in ('observations','next_observations','positions','next_positions','normalized_actions','raw_actions','executed_actions','episode_ids','rewards','terminated','truncated')}
        np.savez_compressed(trajectory_path,**data.get('saved',{}),**arrays,returns=returns,
            successes=np.array([np.nan if value is None else value for value in successes]),collisions=data['collisions'],lengths=lengths,episode_offsets=np.r_[0,np.cumsum(lengths)])
        artifact['trajectories']=str(trajectory_path)
    if config.get('output'):write_json(output/'evaluation'/f'step_{int(step):09d}.json',artifact)
    for video_path,selected_episode,frames in data.get('selected_videos',[]):
        video={**artifact,'video':str(video_path),'video_sha256':sha256(video_path),'frames':frames,'fps':config.get('video_fps',20),
            'stride':max(1,int(config.get('video_stride',2))),'selected_episode':selected_episode,'selected_return':returns[selected_episode],'selected_success':successes[selected_episode],
            'selection_rule':'first held-out episode from fixed independent seed' if selected_episode==0 else 'first failure episode in fixed held-out evaluation order',
            'video_role':'representative_and_first_failure' if selected_episode==0 and data.get('first_failure')==0 else 'representative' if selected_episode==0 else 'first_failure',
            'trajectory_sha256':sha256(trajectory_path) if trajectory_path else None,'learned_policy':True,'demonstration_playback':False,
            'camera':config.get('video_camera','declared simulator default or fixed toy projection'),'rendering':data.get('video_rendering','rendered during actual policy evaluation')}
        write_json(video_path.with_suffix('.json'),video)
    return result

def evaluate_agent(agent, config, metadata, step=0, env=None, *, dataset=None):
    # Simulator constructors and close hooks can consume process globals too.
    import random
    numpy_state=np.random.get_state();python_state=random.getstate()
    try:
        seed=int(config.get('evaluation_seed',20261102));np.random.seed(seed);random.seed(seed)
        return _evaluate_agent_impl(agent,config,metadata,step,env,dataset)
    finally:
        np.random.set_state(numpy_state);random.setstate(python_state)


def _evaluate_agent_impl(agent, config, metadata, step=0, env=None, dataset=None):
    seed=int(config.get('evaluation_seed',20261102))
    if metadata.get('kind')=='bandit' or config.get('env')=='bandit':return evaluate_bandit(agent,config,metadata,seed)
    if metadata.get('kind')=='bdpo_original_toy':raise ValueError('Use original BDPO runner for its exact reward convention')
    own_env=env is None
    if own_env:env=_make_evaluation_env(config,metadata)
    try:
        from doublemdp.toys.core import Navigation
        if type(env) is Navigation and config.get('vectorized_toy_evaluation',True):
            from doublemdp.evaluation_navigation import evaluate_navigation
            return evaluate_navigation(agent,config,metadata,env,seed,step)
        result=evaluate_rollouts(agent,config,env,seed,metadata=metadata,step=step)
        task=config.get('data',{}).get('id') or metadata.get('spec_id','')
        if task.startswith('ogbench:pointmaze-'):
            from doublemdp.visualization.pointmaze_actor import write_diagnostics
            result.update(write_diagnostics(agent, config, metadata, step, env, dataset))
        return result
    finally:
        if own_env:env.close()
def load_run(path):
    from doublemdp.data import OfflineDataset
    from doublemdp.train import archive_config,restore_agent
    path=Path(path)
    checkpoint,identity=load_checkpoint(path if path.suffix==".pkl" else path/"checkpoint.pkl",with_identity=True)
    checkpoint["artifact_identity"]=identity
    config=dict(checkpoint["config"])
    run_directory=config.get('output',str(path.parent if path.suffix=='.pkl' else path))
    config_archive=archive_config(run_directory,config)
    config.setdefault('output',run_directory)
    # A caller may load an older immutable checkpoint. Preserve the hash read
    # from that exact open file, even if checkpoint.pkl is replaced meanwhile.
    config['checkpoint_reference']=identity['path']
    config['_loaded_checkpoint_identity']=identity
    config['config_reference']=str(config_archive)
    if checkpoint.get("format",1)>=2:
        from doublemdp.train import load_source
        from doublemdp.registry import PROTOCOLS
        dataset,opened_env,shard=load_source(config)
        try:
            if hasattr(dataset,'freeze_preprocessing'):dataset.freeze_preprocessing()
            if config.get("profile") in PROTOCOLS or 'preprocessing_profile' in config:
                from doublemdp.experiments.preprocessing import PreparedSource,prepare_source
                if not isinstance(dataset,PreparedSource):dataset=prepare_source(dataset,config)
            if shard:shard.load_state_dict(checkpoint["sampler"]);dataset=shard.dataset
            else:dataset.load_state_dict(checkpoint["sampler"])
            metadata=dataset.metadata
            agent=restore_agent(checkpoint["agent"],config["method"],dataset)
        finally:
            if hasattr(dataset,"close"):dataset.close()
            if opened_env is not None:opened_env.close()
        return agent,config,metadata,checkpoint
    if config.get("dataset"):
        dataset=OfflineDataset.load(config["dataset"],reward=config.get("reward","sparse"))
        dataset.sequence_adapter=config.get("rql_sequence_adapter","official")
        dataset.load_state_dict(checkpoint["sampler"])
        metadata=dataset.metadata
    else:
        # Reconstruct only the model's shape, without reloading million-row data.
        cfg=checkpoint["agent"]["config"]
        if config["method"] in RQL_METHODS:
            obs_dim=cfg["observation_dim"] if "observation_dim" in cfg else None
            if obs_dim is None:
                from doublemdp.envs import make_env
                env=make_env(config["env"])
                obs_dim=env.observation_space.shape[-1]
                env.close()
            action_dim=cfg["action_dim"]//cfg["h"]
        else:
            obs_dim,action_dim=checkpoint["agent"]["obs_dim"],checkpoint["agent"]["act_dim"]
        dataset=OfflineDataset({"observations":np.zeros((1,obs_dim)),"next_observations":np.zeros((1,obs_dim)),
                                "actions":np.zeros((1,action_dim)),"rewards":np.zeros(1),"masks":np.zeros(1),"terminals":np.ones(1)})
        metadata={"kind":"ogbench"}
    agent=restore_agent(checkpoint["agent"],config["method"],dataset)
    return agent,config,metadata,checkpoint


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run")
    p.add_argument("--episodes",type=int)
    p.add_argument("--output")
    p.add_argument("--record-video",action="store_true")
    p.add_argument("--evaluation-seed",type=int)
    args=p.parse_args()
    agent,config,metadata,checkpoint=load_run(args.run)
    if args.episodes:
        config["eval_episodes"]=args.episodes
    if args.record_video:config["record_video"]=True
    if args.evaluation_seed is not None:config["evaluation_seed"]=args.evaluation_seed
    result=evaluate_agent(agent,config,metadata,checkpoint["step"])
    write_json(args.output or Path(config["output"])/"reevaluation.json",result)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
