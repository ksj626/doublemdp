#!/usr/bin/env python
"""Audit and record video-only historical RQL representatives without replacing scores."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import html
import importlib.metadata
import json
import os
from pathlib import Path
from queue import Queue
import random
import subprocess
import sys
import time

DEFAULT_ROOT = Path.home() / 'doublemdp_outputs'
SELECTION = 'upper central training seed after sorting final 50-episode success then seed; rank 3 of 4; first locked held-out episode'
LIMITATION = ('Historical checkpoints lack a training-start source-tree archive. Current recorder code and checkpoint bytes are hashed; '
              'this records the retained policy under the current pinned OGBench 1.2 runtime, not retroactive training provenance. '
              'Deterministic v2 reset RNG isolation is a shared-harness evaluation extension, distinct from historical training-coupled simulator randomness. '
              'The one-episode video observation is not a replacement for the saved 50-episode final quantitative evaluation.')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n'); temporary.replace(path)


def protected_files(run):
    return sorted(set(run.glob('evaluation_*.json')) | {p for p in run.iterdir() if p.name in (
        'config.json', 'dataset.json', 'metrics.jsonl', 'metrics.csv', 'status.json', 'runtime.json', 'queued_config.json')})


def audit(root, output):
    groups = {}
    for path in sorted((root / 'runs').glob('rql_*_official_code_seed*/config.json')):
        config = json.loads(path.read_text()); run = path.parent
        status_path = run / 'status.json'
        if not status_path.exists(): continue
        status = json.loads(status_path.read_text()); budget = int(config['steps'])
        if status.get('status') != 'complete' or status.get('step') != budget: continue
        score_path = run / f'evaluation_{budget}.json'
        if not score_path.exists(): raise ValueError(f'Missing final metrics: {run}')
        score = json.loads(score_path.read_text())
        if config.get('eval_episodes') != 50 or 'evaluation_seed' not in config:
            raise ValueError(f'Unexpected historical evaluation protocol: {run}')
        checkpoint = run / f'checkpoint_{budget:09d}.pkl'
        if not checkpoint.exists(): raise FileNotFoundError(checkpoint)
        row = dict(run=str(run), seed=int(config['seed']), success=float(score['success']), step=budget,
                   checkpoint=str(checkpoint), checkpoint_bytes=checkpoint.stat().st_size,
                   config=str(path), config_sha256=digest(path), metrics=str(score_path), metrics_sha256=digest(score_path),
                   evaluation_seed=int(config['evaluation_seed']), historical_episodes=50,
                   existing_video_paths=[str(p) for p in sorted(run.rglob('*.mp4'))])
        groups.setdefault(config['env'], []).append(row)
    conditions = []
    for task, rows in sorted(groups.items()):
        if sorted(row['seed'] for row in rows) != [0, 1, 2, 3]: raise ValueError(f'Need four independent seeds: {task}')
        if len({row['evaluation_seed'] for row in rows}) != 1: raise ValueError(f'Evaluation seeds differ: {task}')
        selected = sorted(rows, key=lambda row: (row['success'], row['seed']))[len(rows)//2]
        conditions.append(dict(task=task, seeds=rows, selected=selected, selection_rule=SELECTION,
            existing_video_count=sum(len(row['existing_video_paths']) for row in rows)))
    plan = dict(format=1, role='video_only_historical_condition_representatives', output=str(output.resolve()),
                root=str(root.resolve()), conditions=conditions, condition_count=len(conditions),
                historical_run_count=sum(len(rows) for rows in groups.values()),
                missing_condition_videos=sum(not row['existing_video_count'] for row in conditions),
                provenance_limitations=LIMITATION, training_interactions=0)
    write(output/'audit.json', plan)
    return plan


def validate_inputs(selected):
    for key in ('config', 'metrics'):
        if digest(selected[key]) != selected[key+'_sha256']: raise ValueError(f'Historical {key} changed after selection')


def search_failure(agent,config,metadata,env,*,first_policy_calls,cap=50,progress_path=None):
    """Continue the same locked episode/action-seed sequence without rendering."""
    import numpy as np
    from doublemdp.evaluate import policy_actions,_observation_transform,_action_transform,_rng_state
    rng=np.random.RandomState(config['evaluation_seed'])
    for _ in range(first_policy_calls):rng.randint(2**31-1)
    rows=[]
    for episode in range(1,cap):
        state=dict(action_rng=rng.get_state(),global_numpy_rng=np.random.get_state(),python_rng=random.getstate(),
                   action_space_rng=_rng_state(getattr(env.action_space,'_np_random',None)))
        if progress_path:write(progress_path,dict(status='running_episode',episode=episode,completed_episodes=rows))
        obs,info=env.reset(seed=config['evaluation_seed']+episode)
        queue=[];success=0.;reward_sum=0.;normalized=[];raws=[];executed=[]
        while True:
            chunk=policy_actions(agent,_observation_transform(obs,metadata),config['method'],int(rng.randint(2**31-1)))[0]
            if not queue:queue.extend(chunk)
            action=np.asarray(queue.pop(0));raw=_action_transform(action,metadata)
            clipped=np.clip(raw,env.action_space.low,env.action_space.high)
            obs,reward,term,trunc,info=env.step(clipped)
            success=max(success,float(info.get('success',0.)));reward_sum+=float(reward)
            normalized.append(action.copy());raws.append(raw.copy());executed.append(clipped.copy())
            if term or trunc:break
        arrays=dict(normalized_actions=np.asarray(normalized),raw_actions=np.asarray(raws),executed_actions=np.asarray(executed))
        rows.append(dict(episode=episode,seed=config['evaluation_seed']+episode,success=success,return_value=reward_sum,
                         transitions=len(executed),executed_actions_sha256=hashlib.sha256(arrays['executed_actions'].tobytes()).hexdigest()))
        if progress_path:write(progress_path,dict(status='episode_complete',episode=episode,completed_episodes=rows))
        if success<1:return rows,state,arrays
    return rows,None,None


def verify_replay(path,expected):
    import numpy as np
    with np.load(path,allow_pickle=False) as replay:
        for key,array in expected.items():
            if not np.array_equal(replay[key],array):raise RuntimeError(f'Failure replay {key} differs from selected search rollout')


def verify_cached_record(record):
    if digest(record['selected']['checkpoint'])!=record['checkpoint_identity']['sha256']:
        raise ValueError('Historical checkpoint bytes changed after recording')
    for path,checksum in record['preserved_original_artifacts'].items():
        if digest(path)!=checksum:raise ValueError(f'Historical artifact changed after recording: {path}')
    for item in record['videos']:
        if digest(item['video'])!=item['video_sha256']:raise ValueError('Recorded historical video bytes changed')
        sidecar=json.loads(Path(item['metadata']).read_text())
        if sidecar['checkpoint_sha256']!=record['checkpoint_identity']['sha256']:
            raise ValueError('Video metadata checkpoint identity differs')
        if digest(sidecar['config_path'])!=sidecar['config_sha256']:raise ValueError('Archived video configuration changed')


def record(plan, task):
    from doublemdp.evaluate import load_run,evaluate_rollouts,_isolated_evaluation_rng,EVALUATION_RNG_PROTOCOL
    from doublemdp.envs import make_env
    from doublemdp.experiments.code_identity import snapshot_code
    condition = next(row for row in plan['conditions'] if row['task'] == task)
    selected = condition['selected']; validate_inputs(selected)
    destination = Path(plan['output']) / task; destination.mkdir(parents=True, exist_ok=True)
    completed = destination/'video_only.json'
    cached=None
    if completed.exists():
        old = json.loads(completed.read_text())
        if old.get('status') == 'complete' and old['selected'] == selected:
            verify_cached_record(old)
            if old.get('environment_rng_protocol')!=EVALUATION_RNG_PROTOCOL:raise ValueError('Preserve and archive earlier seed-only recordings before recording the corrected v2 protocol')
            if 'failure_evidence' in old:return old
    start = time.perf_counter(); run = Path(selected['run'])
    before = {str(p): digest(p) for p in protected_files(run)}
    write(destination/'recorder_status.json', dict(status='running',task=task,pid=os.getpid(),started_at=time.time()))
    snapshot_dir=destination/'recorder_source'/f'attempt_{time.time_ns()}'
    identity = snapshot_code(snapshot_dir)
    agent, config, metadata, checkpoint = load_run(selected['checkpoint'])
    frozen_config = json.loads(Path(selected['config']).read_text())
    if checkpoint['config'] != frozen_config: raise ValueError('Saved checkpoint and historical config.json differ')
    if checkpoint['step'] != selected['step']: raise ValueError('Wrong checkpoint budget')
    original_config = destination/'original_training_config.json'
    original_config.write_bytes(Path(selected['config']).read_bytes())
    config.update(output=str(destination), eval_episodes=1, evaluation_seed=selected['evaluation_seed'],
        record_video=True, video_width=384, video_height=384, video_stride=2, video_fps=20,
        config_reference=str(original_config), checkpoint_reference=selected['checkpoint'],
        checkpoint_selection=SELECTION, video_camera='pinned OGBench simulator default, 384 by 384')
    dataset_path = run/'dataset.json'
    dataset_record = json.loads(dataset_path.read_text()) if dataset_path.exists() else {}
    metadata = {**metadata, **dataset_record}
    env = make_env(task, width=384, height=384)
    failure=dict(required=selected['success']<1,cap_episodes=50,search_interactions=0,replay_interactions=0,
                 status='not_required_historical_score_one',search_episodes=[])
    try:
        first_end={}
        observed=evaluate_rollouts(agent,config,env,seed=config['evaluation_seed'],episodes=1,metadata=metadata,
                                   step=checkpoint['step'],rng_state_sink=first_end.update)
        write(destination/'primary_recording_progress.json',dict(status='complete',observed=observed,environment_rng_protocol=EVALUATION_RNG_PROTOCOL))
        if observed.get('success',0.)<1:failure.update(status='first_fixed_episode_is_failure',episode=0)
        elif failure['required']:
            with _isolated_evaluation_rng(env,config['evaluation_seed'],first_end):
                rows,state,expected=search_failure(agent,config,metadata,env,first_policy_calls=int(observed['policy_calls']),progress_path=destination/'failure_search_progress.json')
            failure.update(search_episodes=rows,search_interactions=sum(row['transitions'] for row in rows))
            if state is None:failure['status']='no_failure_observed_within_locked_50_episode_cap'
            else:
                episode=rows[-1]['episode'];failure_output=destination/'first_failure';failure_output.mkdir(exist_ok=True)
                import numpy as np
                np.savez_compressed(failure_output/'search_actions.npz',**expected)
                replay_config={**config,'output':str(failure_output)}
                replay=evaluate_rollouts(agent,replay_config,env,seed=config['evaluation_seed']+episode,episodes=1,
                    metadata=metadata,step=checkpoint['step'],action_rng_state=state['action_rng'],reset_rng_state=state)
                verify_replay(failure_output/'evaluation'/f"step_{checkpoint['step']:09d}.trajectories.npz",expected)
                if replay.get('success')!=rows[-1]['success'] or replay['return_mean']!=rows[-1]['return_value']:
                    raise RuntimeError('Failure replay outcome differs from search rollout')
                failure.update(status='first_failure_recorded_and_action_verified',episode=episode,
                    replay_interactions=int(replay['eval_interactions']),action_replay_verified=True)
                write(failure_output/'search_identity.json',dict(episode=episode,environment_seed=config['evaluation_seed']+episode,
                    action_rng_state=[state['action_rng'][0],state['action_rng'][1].tolist(),int(state['action_rng'][2]),int(state['action_rng'][3]),float(state['action_rng'][4])],
                    global_numpy_rng_state=[state['global_numpy_rng'][0],state['global_numpy_rng'][1].tolist(),int(state['global_numpy_rng'][2]),int(state['global_numpy_rng'][3]),float(state['global_numpy_rng'][4])],
                    python_rng_state=state['python_rng'],action_space_rng_state=state['action_space_rng'],
                    checkpoint_sha256=checkpoint['artifact_identity']['sha256'],config_sha256=digest(original_config),
                    dataset_metadata_sha256=digest(dataset_path),search_episode=rows[-1],quantitative_evaluation=False))
    finally: env.close()
    after = {str(p): digest(p) for p in protected_files(run)}
    if before != after: raise RuntimeError('Original quantitative training artifacts changed during video recording')
    runtime={name:importlib.metadata.version(name) for name in ('jax','ogbench','mujoco','gymnasium','imageio')}
    videos=[]
    for path in sorted(destination.glob('**/evaluation/*_episode*.json')):
        row=json.loads(path.read_text())
        row.update(artifact_role='video_only_historical', quantitative_evaluation=False,
                   original_run=str(run), original_final_metrics=selected['metrics'],
                   original_final_metrics_sha256=selected['metrics_sha256'],
                   provenance_limitations=LIMITATION, training_source_snapshot_available=False,
                   dataset_metadata_sha256=digest(dataset_path),historical_dataset_sources=dataset_record.get('sources',[]),
                   runtime=runtime,render_backend=os.environ.get('MUJOCO_GL'))
        if 'first_failure' in path.parts:
            row.update(selected_episode=failure['episode'],video_role='first_failure',
                       selection_rule='first failure in locked sequential held-out episodes; cap50; exact action-verified policy replay',
                       failure_search_interactions=failure['search_interactions'],failure_replay_interactions=failure['replay_interactions'])
            state_reference=destination/'first_failure/search_identity.json'
            row['reset_rng_state_reference']=str(state_reference);row['reset_rng_state_reference_sha256']=digest(state_reference)
            # The scope is initially seeded, then those reset domains are
            # replaced by saved states. Do not label the temporary seed as the
            # effective simulator RNG seed of the replay.
            options=dict(row['evaluation_rng_options']);options['scope_initialization_seed']=options['environment_reset_seed']
            options.update(global_numpy_seed=None,python_seed=None,action_space_seed=None)
            row['evaluation_rng_options']=options
        write(path,row); videos.append(dict(video=row['video'],video_sha256=row['video_sha256'],metadata=str(path)))
    if not videos: raise RuntimeError('No video was produced')
    for artifact in destination.glob(f"**/evaluation/step_{checkpoint['step']:09d}.json"):
        row=json.loads(artifact.read_text());row.update(artifact_role='video_only_historical',quantitative_evaluation=False,
            original_final_metrics=selected['metrics'],provenance_limitations=LIMITATION);write(artifact,row)
    result=dict(status='complete',task=task,selected=selected,selection_rule=SELECTION,artifact_role='video_only_historical',
        quantitative_evaluation=False,observed_video_episode=observed,videos=videos,training_interactions=0,
        evaluation_interactions=int(observed['eval_interactions'])+failure['search_interactions']+failure['replay_interactions'],
        primary_video_interactions=int(observed['eval_interactions']),failure_evidence=failure,
        environment_rng_protocol=EVALUATION_RNG_PROTOCOL,
        condition_video_evidence_complete=not failure['required'] or failure['status'] in ('first_fixed_episode_is_failure','first_failure_recorded_and_action_verified'),
        wall_seconds=time.perf_counter()-start+(cached['wall_seconds'] if cached else 0),
        preserved_original_artifacts=before,training_source_snapshot_available=False,
        recorder_source_tree_hash=identity['tree_hash'],recorder_source_archive=str(snapshot_dir),provenance_limitations=LIMITATION,
        checkpoint_identity=checkpoint['artifact_identity'],
        runtime=runtime)
    write(completed,result);write(destination/'recorder_status.json',dict(status='complete',wall_seconds=result['wall_seconds']))
    return result


def publish_index(plan):
    output=Path(plan['output']);rows=[]
    for condition in plan['conditions']:
        path=output/condition['task']/'video_only.json'
        if path.exists(): rows.append(json.loads(path.read_text()))
    summary=dict(conditions=len(plan['conditions']),completed=len(rows),remaining=len(plan['conditions'])-len(rows),
        evaluation_interactions=sum(row['evaluation_interactions'] for row in rows),training_interactions=0,
        total_worker_wall_seconds=sum(row['wall_seconds'] for row in rows),records=rows,
        quantitative_evaluation=False,provenance_limitations=LIMITATION)
    summary['missing_required_failure_video']=[row['task'] for row in rows if not row.get('condition_video_evidence_complete',False)]
    summary['interaction_totals_scope']='Completed accepted condition recordings only; diagnostic probes and superseded/interrupted attempts are listed separately.'
    probe=output/'rng_replay_probe/result.json'
    if probe.exists():summary['additional_rng_probe']=dict(artifact=str(probe),interactions=json.loads(probe.read_text())['interactions'])
    superseded=output/'superseded_attempts.json'
    if superseded.exists():summary['superseded_attempts']=dict(artifact=str(superseded),total_interactions_exact=None,reason='Earlier interrupted/reset-RNG-incomplete attempts have retained artifacts and explicit accounting limitations.')
    write(output/'manifest.json',summary)
    page=['<!doctype html><meta charset="utf-8"><title>Historical RQL policy videos</title>',
          '<h1>Historical RQL policy videos</h1><p>'+html.escape(LIMITATION)+'</p>',
          '<p>'+html.escape(SELECTION)+'</p><p>Recorded '+str(len(rows))+' / '+str(len(plan['conditions']))+' conditions.</p>']
    if superseded.exists():page.append('<p><a href="superseded_attempts.json">Preserved earlier attempts and their interaction-accounting limits</a></p>')
    for row in rows:
        video=Path(row['videos'][0]['video']).relative_to(output)
        page.append('<h2>'+html.escape(row['task'])+'</h2><p>Training seed '+str(row['selected']['seed'])+
            '; original 50-episode success '+str(row['selected']['success'])+'</p><video controls width="384" src="'+html.escape(str(video))+'"></video>')
        for item in row['videos'][1:]:page.append('<p>First observed failure</p><video controls width="384" src="'+html.escape(str(Path(item['video']).relative_to(output)))+'"></video>')
        if not row.get('condition_video_evidence_complete',False):page.append('<p>Required failure evidence pending or not observed within the locked cap.</p>')
    (output/'index.html').write_text('\n'.join(page))
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    p.add_argument('--output',type=Path,default=DEFAULT_ROOT/'expansion/historical_policy_videos')
    p.add_argument('--audit-only',action='store_true');p.add_argument('--tasks',nargs='+');p.add_argument('--worker-task')
    p.add_argument('--workers',type=int,default=2);p.add_argument('--timeout',type=int,default=900)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    if args.worker_task:
        plan=json.loads((args.output/'audit.json').read_text());result=record(plan,args.worker_task)
        print(json.dumps({k:result[k] for k in ('task','wall_seconds','evaluation_interactions')}),flush=True);return
    plan=audit(args.root,args.output)
    if args.audit_only:print(json.dumps({k:plan[k] for k in ('condition_count','historical_run_count','missing_condition_videos')}));return
    selected=args.tasks or [row['task'] for row in plan['conditions'] if not row['existing_video_count']]
    if not 1<=args.workers<=4:raise ValueError('Use one to four bounded CPU workers')
    if not set(selected)<=set(row['task'] for row in plan['conditions']):raise ValueError('Unknown task')
    available=sorted(os.sched_getaffinity(0));slots=Queue()
    for i in range(args.workers):slots.put(available[2*i:2*i+2])
    def worker(item):
        index,task=item;destination=args.output/task;destination.mkdir(parents=True,exist_ok=True)
        env={**os.environ,'CUDA_VISIBLE_DEVICES':'','JAX_PLATFORMS':'cpu','MUJOCO_GL':'osmesa','OMP_NUM_THREADS':'1',
             'OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','TF_NUM_INTRAOP_THREADS':'1','TF_NUM_INTEROP_THREADS':'1',
             'XLA_FLAGS':'--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1'}
        # Existing isolated software-renderer libraries; no global installation or GPU context.
        mesa=Path(os.environ.get('DOUBLEMDP_OSMESA_LIB',Path.home()/'miniforge3/envs/doublemdp-robomimic/lib'))
        if not (mesa/'libOSMesa.so').exists():raise FileNotFoundError('Set DOUBLEMDP_OSMESA_LIB to the isolated OSMesa library directory')
        env['LD_LIBRARY_PATH']=str(mesa)+os.pathsep+env.get('LD_LIBRARY_PATH','');env['PYOPENGL_PLATFORM']='osmesa'
        cpus=slots.get()
        cmd=['taskset','-c',','.join(map(str,cpus)),sys.executable,str(Path(__file__).resolve()),
             '--output',str(args.output),'--worker-task',task]
        try:
            with (destination/'recorder.log').open('a') as log: proc=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=args.timeout)
            result=dict(task=task,returncode=proc.returncode)
        except subprocess.TimeoutExpired:result=dict(task=task,error='bounded CPU recording timeout',timeout=args.timeout)
        finally:slots.put(cpus)
        if result.get('returncode')!=0:write(destination/'recorder_status.json',dict(status='failed',**result))
        return result
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(worker,item) for item in enumerate(selected)]):
            print(json.dumps(future.result()),flush=True);publish_index(plan)
    print(json.dumps({k:v for k,v in publish_index(plan).items() if k!='records'}),flush=True)


if __name__=='__main__':main()
