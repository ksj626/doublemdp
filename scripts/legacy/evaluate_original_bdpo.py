#!/usr/bin/env python
"""Final original BDPO HalfCheetah evaluation plus a separate genuine policy video.

Native ten-episode quantitative evaluation uses bdpo_d4rl_evaluate unchanged.
Video-only evaluation uses the versioned shared harness and never replaces it.
This entry point rejects incomplete runs and the separate source_loop profile.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

BUDGET=2_000_000
TASK='halfcheetah-medium-v2'


class NotReady(ValueError):pass


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp');temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def check_metadata(metadata):
    if metadata.get('status')!='complete':raise NotReady('Original learner has not completed; no simulator or policy evaluation was launched')
    cfg=metadata.get('config',{})
    if metadata.get('task')!=TASK or cfg.get('profile')!='official_code':
        raise ValueError('This entry point preserves the original HalfCheetah paper-budget run; source_loop is a separate profile')
    if any(cfg.get(key)!=BUDGET for key in ('pretrain_steps','train_steps')):
        raise ValueError('Expected the original 2M behavior + 2M RL budget')
    if metadata.get('completed_pretrain_steps')!=BUDGET or metadata.get('completed_train_steps')!=BUDGET:
        raise NotReady('Run metadata does not certify the full original budget')
    pid=metadata.get('pid')
    if pid:
        try:command=Path(f'/proc/{int(pid)}/cmdline').read_bytes().replace(b'\0',b' ').decode()
        except FileNotFoundError:command=''
        if 'doublemdp.agents.diffusion.bdpo.experiment' in command:raise NotReady('Original learner process is still alive')
    if metadata.get('online_training_interactions',0)!=0 or metadata.get('oracle_training_queries',0)!=0:
        raise ValueError('Expected the original strictly offline run')


def check_checkpoint(saved,metadata):
    import numpy as np
    check_metadata(metadata);agent=saved['agent'];experiment=saved.get('experiment',{})
    if agent['config']!=metadata['config']:raise ValueError('Checkpoint and run algorithm configuration differ')
    if agent.get('pretraining') or agent.get('pretrain_counter')!=BUDGET or agent.get('train_counter')!=BUDGET:
        raise NotReady('Checkpoint has not reached the exact original phase budgets')
    identity=lambda x:{k:v for k,v in x.items() if k!='path'}
    if experiment.get('task')!=metadata['task'] or experiment.get('seed')!=metadata['seed']:
        raise ValueError('Checkpoint task/training seed differs from run metadata')
    if identity(experiment.get('dataset',{}))!=identity(metadata['dataset']):raise ValueError('Checkpoint dataset/preprocessing identity differs')
    mean=np.asarray(metadata['dataset'].get('obs_mean'));std=np.asarray(metadata['dataset'].get('obs_std'))
    if mean.shape!=(agent['obs_dim'],) or std.shape!=mean.shape or not np.array_equal(mean,np.zeros_like(mean)) or not np.array_equal(std,np.ones_like(std)):
        raise ValueError('Original native worker expects raw observations (norm_obs=False); nonidentity observation statistics are unsupported')


def wait_until_ready(run,poll_seconds=60.,timeout=0.):
    """Wait only for certified completion; never initialize a policy or simulator."""
    if poll_seconds<=0 or timeout<0:raise ValueError('Poll interval must be positive and timeout nonnegative')
    start=time.monotonic()
    while True:
        try:metadata=json.loads((Path(run)/'run.json').read_text())
        except (json.JSONDecodeError,FileNotFoundError) as error:
            # The original learner publishes run.json with write_text. A poll
            # can see its truncated/partially written file; this is not ready.
            metadata={};pending=NotReady(f'Original run metadata is temporarily incomplete or unavailable: {type(error).__name__}')
        else:
            try:check_metadata(metadata);return
            except NotReady as error:
                if metadata.get('status') in ('failed','error','interrupted'):
                    raise NotReady(f'Learner stopped with status {metadata["status"]}; explicit recovery is required') from error
                pending=error
        elapsed=time.monotonic()-start
        if timeout and elapsed>=timeout:raise NotReady('Timed out waiting for original learner completion') from pending
        print(json.dumps(dict(waiting=True,status=metadata.get('status','metadata_unavailable'),completed_train_steps=metadata.get('completed_train_steps'),reason=str(pending))),flush=True)
        time.sleep(min(poll_seconds,timeout-elapsed) if timeout else poll_seconds)


@contextmanager
def postprocessing_lock(run):
    """Exclude duplicate evaluators even when different output paths are supplied."""
    path=Path(run)/'.original_bdpo_postprocess.lock'
    with path.open('a+') as stream:
        try:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as error:raise RuntimeError('Another original BDPO postprocessor holds the run lock') from error
        try:
            stream.seek(0);stream.truncate();stream.write(str(os.getpid()));stream.flush()
            yield
        finally:fcntl.flock(stream,fcntl.LOCK_UN)


def original_files(run):
    return [p for p in run.iterdir() if p.is_file() and p.name in ('run.json','checkpoint.pkl','metrics.jsonl','postprocess.json','INTERRUPTION.json')]


def unchanged(protected):
    for path,checksum in protected.items():
        if sha256(path)!=checksum:raise RuntimeError(f'Original training artifact changed during postprocessing: {path}')


def prepare(run,output=None):
    """Readiness/identity checks precede JAX initialization and environment creation."""
    from doublemdp.logging import load_checkpoint
    run=Path(run).resolve();metadata=json.loads((run/'run.json').read_text());check_metadata(metadata)
    saved,checkpoint_identity=load_checkpoint(run/'checkpoint.pkl',with_identity=True);check_checkpoint(saved,metadata)
    data=Path(metadata['dataset']['path'])
    if sha256(data)!=metadata['dataset']['source_sha256']:raise ValueError('Original raw offline dataset bytes changed')
    protected={str(p):sha256(p) for p in original_files(run)}
    if protected[str(run/'checkpoint.pkl')]!=checkpoint_identity['sha256']:raise RuntimeError('Checkpoint changed during readiness checks')
    result=dict(original_run=str(run),checkpoint_identity=checkpoint_identity,run_metadata_sha256=protected[str(run/'run.json')],
                dataset_sha256=metadata['dataset']['source_sha256'],pretrain_steps=BUDGET,train_steps=BUDGET,
                protected_original_artifacts=protected,observation_preprocessing='raw observations; source norm_obs=False')
    if output is not None:
        output=Path(output).resolve()
        if output==run or run in output.parents:raise ValueError('Use a separate postprocessing directory outside the original training run')
        output.mkdir(parents=True,exist_ok=True)
        checkpoint=output/f"checkpoint_bc{BUDGET}_rl{BUDGET}_{checkpoint_identity['sha256'][:12]}.pkl"
        reference=output/'original_run_metadata.json'
        for source,target in ((run/'checkpoint.pkl',checkpoint),(run/'run.json',reference)):
            if target.exists():
                if sha256(target)!=sha256(source):raise ValueError(f'Immutable postprocessing snapshot differs: {target}')
            else:
                temporary=target.with_suffix(target.suffix+'.tmp');shutil.copyfile(source,temporary);temporary.replace(target)
        unchanged(protected)
        if sha256(checkpoint)!=checkpoint_identity['sha256']:raise RuntimeError('Immutable checkpoint copy differs from loaded checkpoint')
        result.update(checkpoint_reference=str(checkpoint),config_reference=str(reference))
    return saved,metadata,result


def postprocess(args):
    with postprocessing_lock(args.run):return _postprocess(args)


def _postprocess(args):
    saved,metadata,identity=prepare(args.run,args.output)
    output=Path(args.output).resolve();native_output=Path(args.native_output or Path(args.run)/'original_evaluation.json').resolve()
    completed=output/'postprocess_manifest.json'
    if completed.exists():
        prior=json.loads(completed.read_text())
        if prior.get('checkpoint_identity')!=identity['checkpoint_identity'] or prior.get('run_metadata_sha256')!=identity['run_metadata_sha256'] or prior.get('native_seed')!=args.native_seed or prior.get('video_seed')!=args.video_seed or Path(prior['native_quantitative_evaluation']).resolve()!=native_output:
            raise ValueError('Completed postprocessing directory has another checkpoint/config/evaluation identity')
        if sha256(prior['native_quantitative_evaluation'])!=prior['native_quantitative_evaluation_sha256']:
            raise ValueError('Completed native quantitative result changed')
        for video in prior['videos']:
            if sha256(video['path'])!=video['sha256']:raise ValueError('Completed policy video changed')
            if sha256(video['metadata'])!=video['metadata_sha256']:raise ValueError('Completed policy video metadata changed')
        if sha256(Path(args.run)/'video_manifest.json')!=prior['video_manifest_sha256']:raise ValueError('Original-run video pointer changed')
        unchanged(prior['protected_original_artifacts']);return prior
    from doublemdp.experiments.code_identity import snapshot_code
    recorder=snapshot_code(output/'recorder_source'/f'attempt_{time.time_ns()}')
    worker=Path(__file__).resolve().parents[2]/'doublemdp/agents/diffusion/bdpo/d4rl_evaluate.py'
    expected=dict(checkpoint_sha256=identity['checkpoint_identity']['sha256'],config_sha256=identity['run_metadata_sha256'],
                  dataset_sha256=identity['dataset_sha256'],task=TASK,episodes=10,seed=args.native_seed,source_evaluator_sha256=sha256(worker))
    if native_output.exists():
        native=json.loads(native_output.read_text())
        if any(native.get(key)!=value for key,value in expected.items()):raise ValueError('Existing native evaluation has another identity; preserve it and select a separate --native-output')
    else:
        temporary=output/'native/original_evaluation.json';temporary.parent.mkdir(exist_ok=True)
        command=[sys.executable,'-m','doublemdp.agents.diffusion.bdpo.d4rl_evaluate','--checkpoint',identity['checkpoint_reference'],
                 '--task',TASK,'--episodes','10','--seed',str(args.native_seed),'--legacy-python',args.legacy_python,
                 '--runtime',args.runtime,'--output',str(temporary)]
        with (output/'native/launcher.log').open('w') as log:subprocess.run(command,check=True,stdout=log,stderr=subprocess.STDOUT)
        native=json.loads(temporary.read_text())
        if native.get('pretrain_steps')!=BUDGET or native.get('train_steps')!=BUDGET or len(native.get('returns',[]))!=10:
            raise RuntimeError('Native worker returned an incomplete or wrong-budget evaluation')
        import numpy as np
        if not np.isfinite(native['returns']).all() or not np.isfinite(native['normalized_scores']).all():raise FloatingPointError('Native evaluation produced nonfinite scores')
        native.update(expected,mean_return=float(np.mean(native['returns'])),episode_std_return=float(np.std(native['returns'],ddof=1)),
            config_reference=identity['config_reference'],original_run=identity['original_run'],quantitative_evaluation=True,
            evaluation_rng_protocol='original worker: legacy environment seeded once, sequential resets; explicit cumulative policy action-seed tape',
            recording_code_tree_hash=recorder['tree_hash'],provenance='Original paper-budget continuation; not the separate source_loop extra-BC/diagnostic-batch profile')
        unchanged(identity['protected_original_artifacts']);write(native_output,native)
    video_output=output/'video_only'
    config=dict(method='bdpo',profile='original_paper_budget_video_only',seed=metadata['seed'],env=TASK,
        data={'id':'d4rl:'+TASK},steps=2*BUDGET,output=str(video_output),eval_episodes=1,evaluation_seed=args.video_seed,
        record_video=True,video_width=320,video_height=240,video_stride=2,video_fps=10,
        checkpoint_reference=identity['checkpoint_reference'],config_reference=identity['config_reference'],
        _loaded_checkpoint_identity={**identity['checkpoint_identity'],'path':identity['checkpoint_reference']},
        checkpoint_selection='final completed original 2M behavior + 2M RL checkpoint; first fixed held-out video episode',
        evaluation_env_options={'interpreter':args.legacy_python,'log_path':str(output/'video_worker.log')})
    stage_path=output/'video_stage.json'
    stage_identity=dict(checkpoint_sha256=identity['checkpoint_identity']['sha256'],config_sha256=identity['run_metadata_sha256'],
                        dataset_sha256=identity['dataset_sha256'],video_seed=args.video_seed,protocol='isolated_all_domains_v2')
    if stage_path.exists():
        stage=json.loads(stage_path.read_text())
        if stage['identity']!=stage_identity:raise ValueError('Completed video stage has a different evaluation identity')
        for video in stage['videos']:
            if sha256(video['path'])!=video['sha256'] or sha256(video['metadata'])!=video['metadata_sha256']:
                raise ValueError('Completed video stage artifacts changed')
        observed=stage['observed'];videos=stage['videos'];video_recorder=stage['recorder_source']
    else:
        from doublemdp.agents.diffusion.bdpo.agent import BDPOAgent
        from doublemdp.evaluate import evaluate_agent
        agent=BDPOAgent.from_state_dict(saved['agent'])
        observed=evaluate_agent(agent,config,{'kind':'d4rl','spec_id':'d4rl:'+TASK,'sha256':identity['dataset_sha256']},step=2*BUDGET)
        videos=[]
        for path in sorted((video_output/'evaluation').glob('*.json')):
            row=json.loads(path.read_text())
            expected_video=dict(checkpoint_sha256=identity['checkpoint_identity']['sha256'],config_sha256=identity['run_metadata_sha256'],
                dataset_identity=identity['dataset_sha256'],evaluation_seed=args.video_seed,evaluation_rng_protocol='isolated_all_domains_v2',step=2*BUDGET,episodes=1)
            if any(row.get(key)!=value for key,value in expected_video.items()):raise ValueError('Video artifact does not match the frozen checkpoint/config/data/evaluation identity')
            if row.get('video') and (row.get('selected_episode')!=0 or row.get('learned_policy') is not True or sha256(row['video'])!=row.get('video_sha256')):
                raise ValueError('Video must be the genuine first fixed held-out policy episode with matching bytes')
            row.update(artifact_role='video_only_original_bdpo',quantitative_evaluation=False,
                native_quantitative_evaluation=str(native_output),native_quantitative_evaluation_sha256=sha256(native_output),
                original_run=identity['original_run'],original_profile=metadata['config']['profile'],recorder_code_tree_hash=recorder['tree_hash'])
            write(path,row)
            if row.get('video'):videos.append(dict(path=row['video'],sha256=row['video_sha256'],metadata=str(path),metadata_sha256=sha256(path)))
        if not videos:raise RuntimeError('No genuine policy video was produced')
        video_recorder=recorder
        write(stage_path,dict(identity=stage_identity,observed=observed,videos=videos,recorder_source=video_recorder))
    unchanged(identity['protected_original_artifacts'])
    # A lightweight pointer lets existing reporters attach the external video
    # to this original run, without introducing a new training config.json.
    pointer=Path(args.run)/'video_manifest.json';video_metadata=json.loads(Path(videos[0]['metadata']).read_text())
    if pointer.exists():
        previous=json.loads(pointer.read_text())
        if previous!=video_metadata:raise ValueError('Existing original-run video manifest differs; preserve it before publishing another')
    else:write(pointer,video_metadata)
    result=dict(status='complete',**identity,native_quantitative_evaluation=str(native_output),native_quantitative_evaluation_sha256=sha256(native_output),
        native_seed=args.native_seed,video_seed=args.video_seed,
        native_episodes=10,native_raw_return_mean=native['mean_return'],native_normalized_score_mean=native['mean_normalized_score'],
        native_evaluation_interactions=native['evaluation_interactions'],video_evaluation_interactions=int(observed['eval_interactions']),
        video_observation=observed,videos=videos,training_interactions=0,quantitative_source='original ten-episode worker only',
        video_protocol='isolated_all_domains_v2; one first fixed held-out episode, excluded from final quantitative scores',
        video_manifest_sha256=sha256(pointer),
        recorder_source=recorder,video_recorder_source=video_recorder,source_profile='original paper-budget run; separate from source_loop')
    write(output/'postprocess_manifest.json',result);return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path)
    p.add_argument('--check-only',action='store_true');p.add_argument('--device',choices=('cpu','0'),default='cpu')
    p.add_argument('--wait',action='store_true',help='Wait for certified completion before evaluating; no JAX or simulator initialization while waiting')
    p.add_argument('--poll-seconds',type=float,default=60.);p.add_argument('--wait-timeout',type=float,default=0.,help='Seconds; zero waits indefinitely')
    p.add_argument('--native-output',type=Path);p.add_argument('--native-seed',type=int,default=0);p.add_argument('--video-seed',type=int,default=20261102)
    p.add_argument('--legacy-python',default=str(Path.home()/'miniforge3/envs/doublemdp-legacy/bin/python'))
    p.add_argument('--runtime',default=str(Path.home()/'doublemdp_outputs/runtime/mujoco210'));args=p.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES']='' if args.device=='cpu' else '0';os.environ['JAX_PLATFORMS']='cpu' if args.device=='cpu' else 'cuda'
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
    os.environ['DOUBLEMDP_LEGACY_ENV']=str(Path(args.legacy_python).resolve().parents[1])
    runtime=Path(args.runtime).resolve()
    if runtime.name!='mujoco210' or runtime.parent.name!='runtime':p.error('--runtime must follow <outputs>/runtime/mujoco210 for the shared video bridge')
    os.environ['DOUBLEMDP_OUTPUTS']=str(runtime.parents[1])
    try:
        if args.wait:wait_until_ready(args.run,args.poll_seconds,args.wait_timeout)
        if args.check_only:
            _,_,identity=prepare(args.run);print(json.dumps(dict(ready=True,**identity),indent=2));return
        if args.output is None:p.error('--output is required outside --check-only')
        result=postprocess(args);print(json.dumps({k:result[k] for k in ('status','native_raw_return_mean','native_normalized_score_mean','native_evaluation_interactions','video_evaluation_interactions')},indent=2))
    except NotReady as error:
        print(json.dumps(dict(ready=False,reason=str(error))));raise SystemExit(2)


if __name__=='__main__':main()
