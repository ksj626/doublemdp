import importlib.util
import json
from pathlib import Path
import pytest

spec=importlib.util.spec_from_file_location('historical_videos',Path(__file__).parents[2]/'scripts/legacy/record_historical_rql_videos.py')
videos=importlib.util.module_from_spec(spec);spec.loader.exec_module(videos)


def test_audit_median_condition_keeps_quantitative_files(tmp_path):
    task='antmaze-large-navigate-singletask-task1-v0'
    for seed,score in enumerate([.8,.2,.6,.4]):
        run=tmp_path/'runs'/f'rql_{task}_official_code_seed{seed}';run.mkdir(parents=True)
        videos.write(run/'config.json',dict(env=task,steps=1000000,seed=seed,eval_episodes=50,evaluation_seed=1729))
        videos.write(run/'status.json',dict(status='complete',step=1000000))
        videos.write(run/'evaluation_1000000.json',dict(success=score))
        (run/'checkpoint_001000000.pkl').write_bytes(b'fake checkpoint for audit only')
    protected={str(p):videos.digest(p) for p in (tmp_path/'runs').rglob('*.json')}
    plan=videos.audit(tmp_path,tmp_path/'separate_video_output')
    assert plan['condition_count']==1 and plan['historical_run_count']==4
    chosen=plan['conditions'][0]['selected']
    assert chosen['seed']==2 and chosen['success']==.6 and chosen['historical_episodes']==50
    assert plan['missing_condition_videos']==1
    assert protected=={str(p):videos.digest(p) for p in (tmp_path/'runs').rglob('*.json')}
    videos.validate_inputs(chosen)
    Path(chosen['metrics']).write_text('{"success": 0.9}')
    with pytest.raises(ValueError,match='metrics changed'):videos.validate_inputs(chosen)


def test_index_labels_video_only_and_preserves_final_metric(tmp_path):
    task='task';run=tmp_path/task;run.mkdir()
    row=dict(task=task,selected=dict(seed=2,success=.6),videos=[dict(video=str(run/'policy.mp4'))],
             evaluation_interactions=25,wall_seconds=2.)
    videos.write(run/'video_only.json',row)
    summary=videos.publish_index(dict(output=str(tmp_path),conditions=[dict(task=task)]))
    assert summary['completed']==1 and not summary['quantitative_evaluation']
    assert summary['training_interactions']==0 and summary['evaluation_interactions']==25
    assert 'original 50-episode success 0.6' in (tmp_path/'index.html').read_text()


def test_failure_search_replays_exact_rng_and_all_action_representations(tmp_path,monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    from doublemdp import evaluate
    class Env:
        action_space=SimpleNamespace(low=np.array([-1.]),high=np.array([1.]))
        def reset(self,seed):self.seed=seed;self.steps=0;return np.zeros(1),{}
        def step(self,action):
            self.steps+=1
            return np.array([self.steps]),float(action[0]),self.steps==2,False,{'success':float(self.seed==8)}
    class Agent:
        def inference_cost(self):return dict(candidate_count=1,nfe=1)
    def actions(agent,obs,method,seed):return np.array([[[np.random.RandomState(seed).uniform(-1,1)]]])
    monkeypatch.setattr(evaluate,'policy_actions',actions)
    config=dict(method='rql',evaluation_seed=7,output=str(tmp_path),record_video=False)
    metadata=dict(action_normalization={'mean':[.2],'std':[2.]})
    agent=Agent();env=Env()
    rows,state,expected=videos.search_failure(agent,config,metadata,env,first_policy_calls=2,cap=4)
    assert [row['seed'] for row in rows]==[8,9] and rows[-1]['success']==0
    result=evaluate.evaluate_rollouts(agent,config,env,seed=9,episodes=1,metadata=metadata,step=42,action_rng_state=state['action_rng'],reset_rng_state=state)
    path=tmp_path/'evaluation/step_000000042.trajectories.npz';videos.verify_replay(path,expected)
    assert result['eval_interactions']==2 and result['return_mean']==rows[-1]['return_value']
    assert not np.array_equal(expected['normalized_actions'],expected['raw_actions'])
    assert np.all(np.abs(expected['executed_actions'])<=1)
    with pytest.raises(RuntimeError,match='normalized_actions'):
        videos.verify_replay(path,{**expected,'normalized_actions':expected['normalized_actions']+.1})
    # No supplied RNG state retains the original episode-seeded sequence.
    evaluate.evaluate_rollouts(agent,config,env,seed=9,episodes=1,metadata=metadata,step=43)
    rng=np.random.RandomState(9)
    with np.load(tmp_path/'evaluation/step_000000043.trajectories.npz') as original:
        assert original['normalized_actions'][0,0]==actions(agent,None,'rql',rng.randint(2**31-1))[0,0,0]


def test_recording_cache_rejects_changed_checkpoint_or_quantitative_evidence(tmp_path):
    checkpoint=tmp_path/'checkpoint.pkl';checkpoint.write_bytes(b'original')
    metrics=tmp_path/'evaluation_1000000.json';metrics.write_text('{"success":0.8}')
    row=dict(selected={'checkpoint':str(checkpoint)},checkpoint_identity={'sha256':videos.digest(checkpoint)},
             preserved_original_artifacts={str(metrics):videos.digest(metrics)},videos=[])
    videos.verify_cached_record(row)
    checkpoint.write_bytes(b'modified')
    with pytest.raises(ValueError,match='checkpoint bytes'):videos.verify_cached_record(row)
    checkpoint.write_bytes(b'original');metrics.write_text('{"success":1.0}')
    with pytest.raises(ValueError,match='artifact changed'):videos.verify_cached_record(row)
