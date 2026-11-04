"""Original native scores and supplemental videos require the same final identity."""
import copy
import importlib.util
import json
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace
import pytest

spec=importlib.util.spec_from_file_location('original_bdpo_postprocess',Path(__file__).parents[2]/'scripts/legacy/evaluate_original_bdpo.py')
post=importlib.util.module_from_spec(spec);spec.loader.exec_module(post)


def fixture_run(tmp_path):
    data=tmp_path/'raw.hdf5';data.write_bytes(b'fixed offline dataset for identity testing')
    dataset=dict(path=str(data),source_sha256=post.sha256(data),obs_mean=[0.]*17,obs_std=[1.]*17,norm_reward='iql_mujoco')
    config=dict(profile='official_code',pretrain_steps=post.BUDGET,train_steps=post.BUDGET)
    metadata=dict(status='complete',task=post.TASK,seed=0,config=config,dataset=dataset,
                  completed_pretrain_steps=post.BUDGET,completed_train_steps=post.BUDGET,
                  online_training_interactions=0,oracle_training_queries=0)
    saved=dict(agent=dict(config=config,pretraining=False,pretrain_counter=post.BUDGET,train_counter=post.BUDGET,obs_dim=17,act_dim=6),
               experiment=dict(task=post.TASK,seed=0,dataset=dataset))
    run=tmp_path/'original';run.mkdir();(run/'run.json').write_text(json.dumps(metadata));(run/'checkpoint.pkl').write_bytes(pickle.dumps(saved))
    (run/'metrics.jsonl').write_text('{"step":4000000}\n')
    return run,metadata,saved


def test_running_rejected_before_checkpoint_policy_or_simulator_load(tmp_path,monkeypatch):
    run,metadata,_=fixture_run(tmp_path);metadata['status']='running';(run/'run.json').write_text(json.dumps(metadata))
    import doublemdp.logging
    monkeypatch.setattr(doublemdp.logging,'load_checkpoint',lambda *a,**k:pytest.fail('Checkpoint loaded before completion guard'))
    with pytest.raises(post.NotReady,match='not completed'):post.prepare(run,tmp_path/'external')
    assert not (tmp_path/'external').exists()


@pytest.mark.parametrize('field,value',[('pretrain_counter',post.BUDGET+1),('train_counter',post.BUDGET-1),('pretraining',True)])
def test_exact_phase_budget_rejects_partial_and_source_loop_counters(tmp_path,field,value):
    _,metadata,saved=fixture_run(tmp_path);saved['agent'][field]=value
    with pytest.raises(post.NotReady,match='exact original'):post.check_checkpoint(saved,metadata)


def test_dataset_seed_configuration_and_raw_observation_guards(tmp_path):
    _,metadata,saved=fixture_run(tmp_path)
    for mutation,message in [
        (lambda x:x['experiment'].update(seed=1),'task/training seed'),
        (lambda x:x['experiment']['dataset'].update(clip_eps=.1),'dataset/preprocessing'),
        (lambda x:x['agent']['config'].update(profile='source_loop'),'configuration')]:
        changed=copy.deepcopy(saved);mutation(changed)
        with pytest.raises(ValueError,match=message):post.check_checkpoint(changed,metadata)
    normalized=copy.deepcopy(metadata);normalized['dataset']['obs_mean'][0]=.01
    changed=copy.deepcopy(saved);changed['experiment']['dataset']=normalized['dataset']
    with pytest.raises(ValueError,match='raw observations'):post.check_checkpoint(changed,normalized)


def test_snapshot_preserves_original_identity_and_never_adds_training_config(tmp_path):
    run,_,_=fixture_run(tmp_path);before={p.name:p.read_bytes() for p in run.iterdir()}
    output=tmp_path/'postprocessing';_,_,identity=post.prepare(run,output)
    assert {p.name:p.read_bytes() for p in run.iterdir()}==before
    assert not list(output.rglob('config.json')) and not list(output.rglob('run.json'))
    assert Path(identity['config_reference']).name=='original_run_metadata.json'
    assert post.sha256(identity['checkpoint_reference'])==identity['checkpoint_identity']['sha256']
    post.unchanged(identity['protected_original_artifacts'])
    (run/'metrics.jsonl').write_text('changed')
    with pytest.raises(RuntimeError,match='training artifact changed'):post.unchanged(identity['protected_original_artifacts'])


def test_dataset_bytes_and_output_inside_training_run_are_rejected(tmp_path):
    run,metadata,_=fixture_run(tmp_path)
    with pytest.raises(ValueError,match='separate postprocessing'):post.prepare(run,run/'new')
    Path(metadata['dataset']['path']).write_bytes(b'changed data')
    with pytest.raises(ValueError,match='dataset bytes changed'):post.prepare(run)


def test_wait_uses_metadata_only_and_checks_exact_completion(tmp_path,monkeypatch):
    run,metadata,_=fixture_run(tmp_path);metadata['status']='running';(run/'run.json').write_text(json.dumps(metadata))
    sleeps=[]
    def complete(delay):
        sleeps.append(delay);metadata['status']='complete';(run/'run.json').write_text(json.dumps(metadata))
    monkeypatch.setattr(post.time,'sleep',complete)
    post.wait_until_ready(run,poll_seconds=.01)
    assert sleeps==[.01]
    metadata['status']='failed';(run/'run.json').write_text(json.dumps(metadata))
    with pytest.raises(post.NotReady,match='explicit recovery'):post.wait_until_ready(run)


@pytest.mark.parametrize('partial',['','{"status": "complete",',None])
def test_wait_retries_nonatomic_metadata_publication_without_early_readiness(tmp_path,monkeypatch,partial):
    run,metadata,_=fixture_run(tmp_path);path=run/'run.json'
    if partial is None:path.unlink()
    else:path.write_text(partial)
    sleeps=[]
    def publish(delay):
        sleeps.append(delay);path.write_text(json.dumps(metadata))
    monkeypatch.setattr(post.time,'sleep',publish)
    post.wait_until_ready(run,poll_seconds=.01)
    assert sleeps==[.01]


def test_partial_metadata_wait_obeys_timeout_and_does_not_retry_permanent_read_error(tmp_path,monkeypatch):
    run,_,_=fixture_run(tmp_path);(run/'run.json').write_text('{')
    clock=iter([0.,1.]);monkeypatch.setattr(post.time,'monotonic',lambda:next(clock))
    monkeypatch.setattr(post.time,'sleep',lambda _:pytest.fail('Timeout should precede sleep'))
    with pytest.raises(post.NotReady,match='Timed out'):post.wait_until_ready(run,timeout=.5)
    monkeypatch.setattr(post.time,'monotonic',lambda:0.)
    monkeypatch.setattr(Path,'read_text',lambda *a,**k:(_ for _ in ()).throw(PermissionError('denied')))
    with pytest.raises(PermissionError):post.wait_until_ready(run)


def test_postprocessor_lock_excludes_other_outputs_for_same_original(tmp_path):
    run,_,_=fixture_run(tmp_path)
    with post.postprocessing_lock(run):
        with pytest.raises(RuntimeError,match='holds the run lock'):
            with post.postprocessing_lock(run):pytest.fail('Concurrent evaluator acquired same run lock')
    with post.postprocessing_lock(run):pass


def test_native_scores_and_video_are_separate_resumable_and_identity_guarded(tmp_path,monkeypatch):
    run,_,_=fixture_run(tmp_path);before={p.name:p.read_bytes() for p in run.iterdir()};calls={'native':0,'video':0}
    import doublemdp.experiments.code_identity
    import doublemdp.evaluate
    monkeypatch.setattr(doublemdp.experiments.code_identity,'snapshot_code',lambda path:{'tree_hash':'test source hash'})
    def native(command,**kwargs):
        calls['native']+=1;assert command[command.index('--episodes')+1]=='10'
        post.write(command[command.index('--output')+1],dict(returns=[100.]*10,normalized_scores=[12.]*10,
            mean_normalized_score=12.,pretrain_steps=post.BUDGET,train_steps=post.BUDGET,evaluation_interactions=10_000))
    monkeypatch.setattr(post.subprocess,'run',native)
    monkeypatch.setitem(sys.modules,'doublemdp.agents.diffusion.bdpo.agent',SimpleNamespace(BDPOAgent=SimpleNamespace(from_state_dict=lambda state:object())))
    def video(agent,config,metadata,step):
        calls['video']+=1;assert config['eval_episodes']==1 and step==4_000_000
        assert Path(config['config_reference']).name=='original_run_metadata.json' and metadata['kind']=='d4rl'
        path=Path(config['output'])/'evaluation/video.mp4';path.parent.mkdir(parents=True);path.write_bytes(b'mocked unit test media')
        post.write(path.with_suffix('.json'),dict(video=str(path),video_sha256=post.sha256(path),
            checkpoint_sha256=post.sha256(config['checkpoint_reference']),config_sha256=post.sha256(config['config_reference']),
            dataset_identity=metadata['sha256'],step=step,episodes=1,selected_episode=0,learned_policy=True,
            evaluation_seed=config['evaluation_seed'],evaluation_rng_protocol='isolated_all_domains_v2'))
        return {'return_mean':999.,'eval_interactions':1000}
    monkeypatch.setattr(doublemdp.evaluate,'evaluate_agent',video)
    args=SimpleNamespace(run=run,output=tmp_path/'postprocess',native_output=None,native_seed=0,video_seed=20261102,
                         legacy_python='/unused/python',runtime='/unused/runtime/mujoco210')
    result=post.postprocess(args)
    assert result['native_raw_return_mean']==100. and result['video_observation']['return_mean']==999.
    native_result=json.loads((run/'original_evaluation.json').read_text())
    pointer=json.loads((run/'video_manifest.json').read_text())
    assert native_result['quantitative_evaluation'] is True and pointer['quantitative_evaluation'] is False
    assert pointer['native_quantitative_evaluation']==str(run/'original_evaluation.json')
    assert {name:(run/name).read_bytes() for name in before}==before
    assert not list(args.output.rglob('config.json')) and not (run/'config.json').exists()
    assert post.postprocess(args)==result and calls=={'native':1,'video':1}
    # Recover a completed native/video stage after an interrupted final manifest publication.
    (args.output/'postprocess_manifest.json').unlink()
    assert post.postprocess(args)==result and calls=={'native':1,'video':1}
    Path(result['videos'][0]['path']).write_bytes(b'changed video')
    with pytest.raises(ValueError,match='policy video changed'):post.postprocess(args)


def test_existing_different_video_pointer_is_preserved(tmp_path):
    run,_,_=fixture_run(tmp_path)
    # An original pointer is additional derived evidence; it is never rewritten by prepare.
    pointer=run/'video_manifest.json';pointer.write_text('{"another": "recording"}')
    post.prepare(run,tmp_path/'external')
    assert pointer.read_text()=='{"another": "recording"}'
