import csv
import json
from pathlib import Path
import pytest
from doublemdp.experiments.configuration import resolve_config,config_hash,condition_hash
from doublemdp.experiments.exports import export_experiments,write_csv
from doublemdp.benchmarks.inventory import resolve


def test_task_profiles_variants_and_source_priorities():
    native=resolve_config('rebrac','d4rl:halfcheetah-medium-v2',profile='native_reproduction')
    cfg=native['config'];assert cfg['agent']['actor_bc_coef']==.001 and cfg['protocol']['seeds']==list(range(10,20))
    assert cfg['protocol']['eval_episodes']==10
    port=resolve_config('iql','toy:navigation3d',profile='native_reproduction',overrides={'agent':{'temperature':2.}},seed=3)
    assert port['config']['profile']=='established_or_new_port'
    assert port['config']['eval_episodes']==100 and port['config']['protocol']['seed_count']==5
    p=next(x for x in port['provenance'] if x['parameter']=='agent.temperature')
    assert p['priority']==1000 and p['value']==2.
    advanced=resolve_config('qflow','toy:navigation3d',source_variant='advanced')
    assert advanced['config']['source_variant']=='advanced'
    assert advanced['config']['entry_point']!=resolve_config('qflow','toy:navigation3d')['config']['entry_point']
    other=resolve_config('rebrac','d4rl:halfcheetah-medium-v2',profile='native_reproduction',seed=2)
    assert native['config_hash']!=other['config_hash'] and native['condition_hash']==other['condition_hash']


def test_actual_configs_join_once_null_unrun_scores_and_csv_roundtrip(tmp_path):
    outputs=tmp_path/'outputs';directory=outputs/'expansion/pilots/iql_test';directory.mkdir(parents=True)
    cfg=dict(method='iql',task='halfcheetah-medium-v2',profile='integration',seed=0,agent={'hidden_dims':[8,8]},updates=1)
    (directory/'config.json').write_text(json.dumps(cfg))
    (directory/'run.json').write_text(json.dumps(dict(status='complete_integration',updates=1,training_environment_interactions=0)))
    (directory/'evaluation.json').write_text(json.dumps(dict(mean_return=2.,mean_normalized_score=3.,episodes=3,evaluation_interactions=3000)))
    (directory/'dataset.json').write_text(json.dumps(dict(raw_sha256='abc',train_transitions=20)))
    planned=outputs/'expansion/plans/unrun';planned.mkdir(parents=True);(planned/'config.json').write_text(json.dumps(dict(method='bc',task='halfcheetah-medium-v2',seed=0)))
    rows=[resolve('d4rl:halfcheetah-medium-v2'),resolve('d4rl:minigrid-fourrooms-v0')]
    out=tmp_path/'export';summary=export_experiments(outputs,out,rows=rows,methods=('iql','bc'))
    assert summary['matrix_rows']==4 and summary['execution_target_conditions']==2 and summary['incompatible_rows']==2
    assert summary['final'] is False and summary['verified_video_count']==0
    tables={name:list(csv.DictReader((out/name).open())) for name in ('task_hyperparameters.csv','results.csv','coverage.csv')}
    ids={r['config_id'] for r in tables['task_hyperparameters.csv']}
    assert all(r['config_id'] in ids for r in tables['results.csv'])
    measured=[r for r in tables['results.csv'] if r['record_type']=='measured_run']
    assert len(measured)==1 and float(measured[0]['score'])==3.
    assert len(summary['completed_runs_without_verified_video'])==1
    for line in (out/'resolved_configs.jsonl').read_text().splitlines():
        value=json.loads(line);assert config_hash(value['config'])==value['config_id']
    with pytest.raises(ValueError,match='Duplicate'):write_csv(tmp_path/'duplicate.csv',[{'id':1},{'id':1}],('id',))


def test_missing_evaluation_is_null_and_dead_pid_is_not_running(tmp_path):
    out=tmp_path/'outputs';d=out/'runs/rql_interrupted';d.mkdir(parents=True)
    (d/'config.json').write_text(json.dumps(dict(method='rql',env='maze',seed=0,agent={},profile='integration')))
    (d/'status.json').write_text(json.dumps(dict(status='running',pid=999999999,step=2)))
    (d/'metrics.jsonl').write_text(json.dumps(dict(step=3))+'\n')
    from doublemdp.experiments.exports import collect_runs
    run=collect_runs(out,[])[0]['row']
    assert run['status']=='interrupted_resume_required' and run['score'] is None and run['updates']==3


@pytest.mark.parametrize('status,expected',[('complete','complete'),('failed','failed'),('running','interrupted_resume_required')])
def test_archived_interruption_does_not_override_resumed_terminal_status(tmp_path,status,expected):
    from doublemdp.experiments.exports import collect_runs
    directory=tmp_path/'runs/resumed';directory.mkdir(parents=True)
    (directory/'config.json').write_text(json.dumps(dict(method='bdpo',env='halfcheetah-medium-v2',seed=0,agent={},profile='official_code')))
    (directory/'run.json').write_text(json.dumps(dict(status=status,pid=999999999,updates=4000000)))
    (directory/'INTERRUPTION.json').write_text(json.dumps(dict(status='historical reboot',step=3200000)))
    assert collect_runs(tmp_path,[])[0]['row']['status']==expected


def test_final_flag_requires_every_declared_seed_and_checkpoint_video(tmp_path):
    from doublemdp.experiments.exports import file_hash
    row=resolve('d4rl:halfcheetah-medium-v2');outputs=tmp_path/'outputs'
    from doublemdp.experiments.code_identity import snapshot_code,current_identity
    code=tmp_path/'code';(code/'doublemdp').mkdir(parents=True);(code/'doublemdp/model.py').write_text('test_fixture=1\n')
    for seed in range(5):
        d=outputs/'expansion/runs'/f'bc_{seed}';d.mkdir(parents=True)
        cfg=resolve_config('bc',row,profile='native_reproduction',seed=seed,overrides={
            'execution':{'device':'cuda','allocated_gpu':str(seed%2)},'agent':{'device':'cuda:'+str(seed%2)},
            'dataset':f'/gpu{seed%2}/same_dataset.hdf5','output':str(d)})['config']
        (d/'config.json').write_text(json.dumps(cfg));(d/'checkpoint.pkl').write_bytes(b'test-only-fixture')
        snapshot_code(d,root=code);(d/'code_identity.end.json').write_text(json.dumps(current_identity(code)))
        (d/'run.json').write_text(json.dumps(dict(status='complete',updates=cfg['steps'],training_environment_interactions=0)))
        (d/'dataset.json').write_text(json.dumps(dict(sha256='immutable-test-fixture')))
        (d/'evaluation.json').write_text(json.dumps(dict(mean_return=1.,episodes=100)))
        (d/'policy.mp4').write_bytes(b'test-only-video-fixture')
        (d/'video.json').write_text(json.dumps(dict(path=str(d/'policy.mp4'),step=cfg['steps'],sha256=file_hash(d/'policy.mp4'))))
    summary=export_experiments(outputs,tmp_path/'full',rows=[row],methods=('bc',))
    assert summary['final'] is True
    for seed in (0,1,3,4):(outputs/f'expansion/runs/bc_{seed}/video.json').unlink()
    summary=export_experiments(outputs,tmp_path/'representative',rows=[row],methods=('bc',))
    assert summary['final'] is True and summary['verified_video_count']==1
    assert summary['training_seed_aggregates']==1
    assert len(summary['completed_runs_without_verified_video'])==4 # Diagnostic, not a per-seed requirement.
    measured=[result for result in csv.DictReader((tmp_path/'representative/results.csv').open()) if result['record_type']=='measured_run']
    assert len({result['config_id'] for result in measured})==5 and len(measured)==5
    data=outputs/'expansion/runs/bc_4/dataset.json'
    data.write_text(json.dumps(dict(sha256='different-data')))
    summary=export_experiments(outputs,tmp_path/'different_data',rows=[row],methods=('bc',))
    assert summary['final'] is False and summary['training_seed_aggregates']==2
    data.write_text(json.dumps(dict(sha256='immutable-test-fixture')))
    (outputs/'expansion/runs/bc_2/video.json').unlink()
    summary=export_experiments(outputs,tmp_path/'missing',rows=[row],methods=('bc',))
    assert summary['final'] is False


def test_source_aggregate_replaces_final_score_only_for_current_budget_and_preserves_candidates(tmp_path):
    from doublemdp.experiments.exports import collect_runs
    out=tmp_path/'outputs';d=out/'runs/dac';d.mkdir(parents=True)
    cfg=dict(method='dac',env='toy',seed=0,steps=50,eval_episodes=3,agent={})
    (d/'config.json').write_text(json.dumps(cfg));(d/'status.json').write_text(json.dumps(dict(status='complete',step=50,online_interactions=0)))
    (d/'evaluation_50.json').write_text(json.dumps(dict(return_mean=999.)))
    audit=dict(complete=True,requested_budget=50,completed_steps=50,aggregates=[dict(candidate_count=None,metrics={'return_mean':3.},checkpoint_steps=[10,20,30,40,50])],selected_evaluations=[dict(step=50,episodes=3)])
    (d/'protocol_evaluation.json').write_text(json.dumps(audit))
    row=collect_runs(out,[])[0]['row'];assert row['raw_return']==3. and row['training_protocol_complete']
    audit['requested_budget']=40;(d/'protocol_evaluation.json').write_text(json.dumps(audit))
    assert collect_runs(out,[])[0]['row']['raw_return']==999.
    cfg.update(method='idql');(d/'config.json').write_text(json.dumps(cfg));audit['requested_budget']=50
    audit['aggregates']=[dict(candidate_count=n,metrics={'normalized_score_mean':float(n)},checkpoint_steps=[50]) for n in (16,64,256)]
    (d/'protocol_evaluation.json').write_text(json.dumps(audit))
    rows=[r['row'] for r in collect_runs(out,[])];assert rows[0]['score'] is None
    assert [r['score'] for r in rows[1:]]==[16.,64.,256.]
    assert all(r['record_type']=='measured_policy_condition' for r in rows[1:])


def test_eval_interval_overrides_are_linked_both_ways_with_explicit_provenance():
    for override in ({'eval_interval':17},{'protocol':{'eval_interval':17}}):
        resolved=resolve_config('dac','d4rl:halfcheetah-medium-v2','native_reproduction',overrides=override)
        cfg=resolved['config'];assert cfg['eval_interval']==cfg['protocol']['eval_interval']==17
        provenance={row['parameter']:row for row in resolved['provenance']}
        assert provenance['eval_interval']['priority']==provenance['protocol.eval_interval']['priority']==1000


def test_native_short_budget_and_math_changes_cannot_certify_source_protocol():
    from doublemdp.experiments.exports import _final_protocol
    baseline=resolve_config('iql','d4rl:halfcheetah-medium-v2','native_reproduction')['config']
    shortened=resolve_config('iql','d4rl:halfcheetah-medium-v2','native_reproduction',overrides={
        'steps':1000,'agent':{'temperature':999.},'native_protocol_overrides':[],
        'native_expected_hash':'forged','native_source_protocol_unchanged':True})['config']
    assert baseline['native_source_protocol_unchanged']
    assert shortened['native_expected_hash']==baseline['native_expected_hash']
    assert not shortened['native_source_protocol_unchanged']
    changes={row['parameter']:row for row in shortened['native_protocol_overrides']}
    assert changes['protocol.training_steps']['expected']==baseline['steps']
    assert changes['protocol.training_steps']['actual']==1000
    assert changes['agent.temperature']['actual']==999.
    # Reject this even when a caller supplies the shortened config as its plan.
    complete,missing,reasons=_final_protocol(shortened,[],{})
    assert not complete and 'modified' in reasons[0]
    operational=resolve_config('iql','d4rl:halfcheetah-medium-v2','native_reproduction',overrides={
        'output':'/tmp/other','dataset_dir':'/tmp/data','save_interval':1,'log_interval':1,'agent':{'device':'cpu'}})['config']
    assert operational['native_expected_hash']==baseline['native_expected_hash']
    assert operational['native_protocol_overrides']==[]
    paper=resolve_config('idql','d4rl:halfcheetah-medium-v2','native_reproduction',source_profile='paper_budget')['config']
    assert paper['native_source_protocol_unchanged'] and paper['agent']['training_schedule']=='paper_separate_2_to_1'


@pytest.mark.parametrize('override',[
    {'evaluation_env_options':{'success_timing':'post'}},
    {'evaluation_env_options':{'terminate_on_success':True}},
    {'evaluation_safety_horizon':7},{'eval_horizon':7},{'eval_samples':17},
    {'evaluation_seed':73},{'vectorized_toy_evaluation':False},
    {'evaluation_rng_protocol':'legacy_v1'},{'evaluation_rng_options':{'numpy_seed':3}},
    {'reward':'dense'},{'sparse':True},{'rql_sequence_adapter':'different'},
    {'benchmark_protocol':{'ogbench_version':'1.1.0'}},
    {'future_new_scientific_setting':42},
])
def test_native_guard_covers_all_nonoperational_evaluation_and_data_options(override):
    cfg=resolve_config('rql','ogbench:antmaze-large-navigate-singletask-task1-v0','native_reproduction',overrides=override)['config']
    assert cfg['profile']=='native_reproduction' and not cfg['native_source_protocol_unchanged']
    assert cfg['native_protocol_overrides']


def test_native_guard_ignores_recording_and_storage_options_only():
    cfg=resolve_config('rql','ogbench:antmaze-large-navigate-singletask-task1-v0','native_reproduction',overrides={
        'video_output':'/tmp/video.mp4','video_fps':12,'video_width':320,'save_interval':2,'log_interval':1,
        'dataset_dir':'/other/source/location','device':'cpu'})['config']
    assert cfg['native_source_protocol_unchanged']
    assert cfg['evaluation_rng_protocol']=='isolated_all_domains_v2'
    assert 'distinct from source' in cfg['evaluation_rng_source_relation']


def test_actual_launcher_allocation_is_operational_but_unknown_execution_options_are_scientific():
    configs=[]
    for seed,gpu in ((0,'0'),(1,'1')):
        cfg=resolve_config('diffusion_ql','d4rl:halfcheetah-medium-v2','native_reproduction',seed=seed,overrides={
            'output':f'/tmp/run{seed}','dataset':f'/gpu{gpu}/dataset.hdf5',
            'execution':{'device':'cuda','allocated_gpu':gpu},'agent':{'device':'cuda:0'}})['config']
        assert cfg['native_source_protocol_unchanged'];configs.append(cfg)
    assert condition_hash(configs[0])==condition_hash(configs[1])
    assert config_hash(configs[0])!=config_hash(configs[1])
    assert configs[0]['execution']['allocated_gpu']=='0' and configs[1]['execution']['allocated_gpu']=='1'
    changed=resolve_config('diffusion_ql','d4rl:halfcheetah-medium-v2','native_reproduction',overrides={
        'execution':{'device':'cuda','allocated_gpu':'0','precision':'float16'}})['config']
    assert not changed['native_source_protocol_unchanged']
    assert condition_hash(changed)!=condition_hash(configs[0])


def test_all_methods_goal_and_oracle_goal_are_explicit_shared_new_ports():
    from doublemdp.registry import METHODS
    from doublemdp.benchmarks.inventory import inventory
    tasks=[next(row for row in inventory('ogbench') if row['protocol']==kind) for kind in ('goal_conditioned','goal_conditioned_oracle_goal')]
    for task in tasks:
        policies=[]
        for method in METHODS:
            cfg=resolve_config(method,task,'native_reproduction')['config']
            assert cfg['profile']=='established_or_new_port'
            assert cfg['execution_requirements']['goal_conditioning']=='configured_explicit_common_goal_port'
            assert cfg['protocol']['goal_conditioning']['oracle_goal']==(task['protocol']=='goal_conditioned_oracle_goal')
            assert cfg['data']['id']==task['id'] and cfg['protocol']['seed_count']==5
            assert cfg['agent'].get('h',1)==cfg['agent'].get('horizon_length',1)==1
            assert cfg['protocol']['goal_conditioning']['transition_horizon']==1
            policies.append(cfg['data_options']['goal_sampling'])
        assert all(policy==policies[0] for policy in policies)
        assert policies[0]['sampler']=='ogbench_gcdataset_v1' and policies[0]['current']==.2
    for method,key in (('rql','h'),('qam','horizon_length')):
        with pytest.raises(ValueError,match='horizon1'):
            resolve_config(method,tasks[0],'established_or_new_port',overrides={'agent':{key:2}})
    with pytest.raises(ValueError,match='one-transition'):
        resolve_config('rql',tasks[0],'established_or_new_port',overrides={'protocol':{'sampling':'source_rql'}})


def test_historical_video_only_attaches_to_original_without_replacing_metrics(tmp_path):
    from doublemdp.experiments.exports import collect_runs,file_hash
    outputs=tmp_path/'outputs';original=outputs/'runs/original';original.mkdir(parents=True)
    config=original/'config.json';config.write_text(json.dumps(dict(method='rql',env='task',profile='official_code',seed=2,steps=10,eval_episodes=50,agent={})))
    (original/'status.json').write_text(json.dumps(dict(status='complete',step=10,online_interactions=0)))
    metrics=original/'evaluation_10.json';metrics.write_text(json.dumps(dict(success=.75,return_mean=8.,episodes=50)))
    checkpoint=original/'checkpoint.pkl';checkpoint.write_bytes(b'original policy checkpoint fixture')
    destination=outputs/'expansion/historical_policy_videos/task';destination.mkdir(parents=True)
    video=destination/'policy.mp4';video.write_bytes(b'video fixture')
    sidecar=destination/'video.json';sidecar.write_text(json.dumps(dict(artifact_role='video_only_historical',quantitative_evaluation=False,
        original_run=str(original),original_final_metrics=str(metrics),original_final_metrics_sha256=file_hash(metrics),
        checkpoint_path=str(checkpoint),checkpoint_sha256=file_hash(checkpoint),config_sha256=file_hash(config),
        video=str(video),video_sha256=file_hash(video),step=10,episodes=1,success=0.)))
    marker=destination/'video_only.json';marker.write_text(json.dumps(dict(status='complete',artifact_role='video_only_historical',quantitative_evaluation=False,
        selected=dict(run=str(original),config=str(config),config_sha256=file_hash(config),metrics=str(metrics),metrics_sha256=file_hash(metrics),checkpoint=str(checkpoint)),
        checkpoint_identity=dict(sha256=file_hash(checkpoint)),videos=[dict(metadata=str(sidecar),video=str(video),video_sha256=file_hash(video))],
        observed_video_episode=dict(success=0.,return_mean=-999.))))
    # Even an accidental config/status copy cannot turn the recorder into a run.
    (destination/'config.json').write_bytes(config.read_bytes());(destination/'status.json').write_bytes((original/'status.json').read_bytes())
    found=collect_runs(outputs,[])
    assert len(found)==1 and found[0]['row']['score']==75. and found[0]['row']['evaluation_episodes']==50
    assert found[0]['row']['raw_return']==8. and found[0]['row']['video_present']
    assert len(found[0]['videos'])==1 and found[0]['videos'][0]['config_id']==found[0]['row']['config_id']
    assert found[0]['videos'][0]['quantitative_evaluation'] is False
    video.write_bytes(b'changed video')
    assert not collect_runs(outputs,[])[0]['row']['video_present']
