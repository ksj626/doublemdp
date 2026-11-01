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


def test_final_flag_requires_every_declared_seed_and_checkpoint_video(tmp_path):
    from doublemdp.experiments.exports import file_hash
    row=resolve('d4rl:halfcheetah-medium-v2');outputs=tmp_path/'outputs'
    from doublemdp.experiments.code_identity import snapshot_code,current_identity
    code=tmp_path/'code';(code/'doublemdp').mkdir(parents=True);(code/'doublemdp/model.py').write_text('test_fixture=1\n')
    for seed in range(5):
        d=outputs/'expansion/runs'/f'bc_{seed}';d.mkdir(parents=True)
        cfg=resolve_config('bc',row,profile='native_reproduction',seed=seed)['config']
        (d/'config.json').write_text(json.dumps(cfg));(d/'checkpoint.pkl').write_bytes(b'test-only-fixture')
        snapshot_code(d,root=code);(d/'code_identity.end.json').write_text(json.dumps(current_identity(code)))
        (d/'run.json').write_text(json.dumps(dict(status='complete',updates=cfg['steps'],training_environment_interactions=0)))
        (d/'dataset.json').write_text(json.dumps(dict(sha256='immutable-test-fixture')))
        (d/'evaluation.json').write_text(json.dumps(dict(mean_return=1.,episodes=100)))
        (d/'policy.mp4').write_bytes(b'test-only-video-fixture')
        (d/'video.json').write_text(json.dumps(dict(path=str(d/'policy.mp4'),step=cfg['steps'],sha256=file_hash(d/'policy.mp4'))))
    summary=export_experiments(outputs,tmp_path/'full',rows=[row],methods=('bc',))
    assert summary['final'] is True
    (outputs/'expansion/runs/bc_4/video.json').unlink()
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
