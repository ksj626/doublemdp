"""Synthetic artifact regressions: source selection is distinct from raw curves."""
import json
from pathlib import Path
import pytest
from doublemdp.visualization.comparisons import collect, selected, _independent_runs


def make_run(root, name, method, rows, *, aggregate=None, complete=True, seed=0, **config):
    directory=root/name;directory.mkdir()
    base=dict(method=method,profile='native_reproduction',steps=100,env='fixture',seed=seed,dataset='same-file');base.update(config)
    (directory/'config.json').write_text(json.dumps(base))
    (directory/'dataset.json').write_text(json.dumps({'sha256':'actual-dataset-sha'}))
    (directory/'metrics.jsonl').write_text(''.join(json.dumps(dict(phase='evaluation',**row))+'\n' for row in rows))
    (directory/'status.json').write_text(json.dumps(dict(step=base['steps'],status='complete')))
    if aggregate is not None:
        (directory/'protocol_evaluation.json').write_text(json.dumps(dict(complete=complete,requested_budget=base['steps'],completed_steps=base['steps'],checkpoint_rule='audited_source_rule',aggregates=aggregate,selected_evaluations=[])))
    return directory


def test_source_selected_dql_checkpoint_and_dac_aggregate_are_reported(tmp_path):
    make_run(tmp_path,'dql','diffusion_ql',[dict(step=20,return_mean=3.),dict(step=100,return_mean=99.)],aggregate=[dict(candidate_count=None,metrics={'return_mean':3.},checkpoint_steps=[20])])
    make_run(tmp_path,'dac','dac',[dict(step=60,return_mean=1.),dict(step=100,return_mean=90.)],aggregate=[dict(candidate_count=None,metrics={'return_mean':40.},checkpoint_steps=[60,70,80,90,100])])
    records=collect([tmp_path]);picks=selected(records)
    assert picks['diffusion_ql']['final_value']==3 and picks['diffusion_ql']['representative_checkpoint_step']==20
    assert picks['dac']['final_value']==40 and picks['dac']['representative_checkpoint_step']==100
    assert picks['diffusion_ql']['rows'][-1]['return_mean']==99  # Still a raw curve point.


def test_idql_candidate_conditions_and_source_index_completion_do_not_mix(tmp_path):
    rows=[dict(step=91,evaluation_candidate_count=n,return_mean=float(n)) for n in (2,8)]
    directory=make_run(tmp_path,'idql','idql',rows,aggregate=[dict(candidate_count=n,metrics={'return_mean':float(n)},checkpoint_steps=[91]) for n in (2,8)])
    for count in (2,8):
        evaluation=directory/'selection'/f'candidate_{count}'/'evaluation';evaluation.mkdir(parents=True)
        (evaluation/'step_000000091.trajectories.npz').write_bytes(b'fixture')
    records=collect([tmp_path]);assert len(records)==2 and len({r['group'] for r in records})==2
    assert all(r['final_budget_reached'] for r in records)  # Source last eval need not equal budget.
    for record in records:
        assert len(record['rows'])==1 and record['final_value']==record['candidate_count']
        assert f"candidate_{record['candidate_count']}" in record['trajectory']
        assert selected([record])['idql'] is record


def test_missing_native_selection_is_pending_and_advanced_alias_is_separate(tmp_path):
    make_run(tmp_path,'incomplete','qflow',[dict(step=100,return_mean=8.)],aggregate=None)
    make_run(tmp_path,'advanced','qflow',[dict(step=100,return_mean=1.)],aggregate=[dict(candidate_count=None,metrics={'return_mean':1.},checkpoint_steps=[100])],source_profile='advanced')
    records=collect([tmp_path]);assert len({r['group'] for r in records})==2
    standard=next(r for r in records if r['config'].get('source_profile') is None)
    assert not standard['final_budget_reached'] and selected([standard])=={}
    assert next(r for r in records if r is not standard)['group'][-2]=='qflow_advanced'


def test_dataset_sizes_are_separate_conditions_but_training_seeds_pool(tmp_path):
    for percent in (100, 50, 25):
        for seed in (0, 1):
            make_run(tmp_path, f'{percent}-{seed}', 'fin', [dict(step=100, return_mean=1.)],
                profile='controlled_comparison', seed=seed,
                dataset_subset=dict(percent=percent, strategy='reward_softmax', seed=None))
    records = collect([tmp_path])
    groups = {row['group'] for row in records}
    assert len(groups) == 3
    for group in groups:
        assert len(_independent_runs([r for r in records if r['group'] == group], 'fin')) == 2


def test_duplicate_checkpoint_rows_and_repeated_seed_are_not_independent(tmp_path):
    aggregate=[dict(candidate_count=None,metrics={'return_mean':1.},checkpoint_steps=[100])]
    for name in ('repeat-a','repeat-b'):
        make_run(tmp_path,name,'bc',[dict(step=100,return_mean=1.),dict(step=100,return_mean=1.)],aggregate=aggregate)
    records=collect([tmp_path]);assert all(len(r['rows'])==1 for r in records)
    with pytest.raises(ValueError,match='duplicate training seed'):_independent_runs(records,'bc')


@pytest.mark.parametrize('count',[4,8])
def test_representative_uses_declared_upper_median_and_source_score(count,tmp_path):
    for seed in range(count):
        make_run(tmp_path,f'run{seed}','fql',[dict(step=1,return_mean=9999.),dict(step=100,return_mean=float(count-seed))],seed=seed,
            aggregate=[dict(candidate_count=None,metrics={'return_mean':float(seed)},checkpoint_steps=[80,90,100])])
    chosen=selected(collect([tmp_path]))['fql']
    assert chosen['seed']==count//2 and chosen['final_value']==count//2
    assert chosen['representative_checkpoint_step']==100


@pytest.mark.parametrize('mutation',['extended_budget','later_progress'])
def test_stale_native_selection_never_certifies_extended_resume(tmp_path,mutation):
    directory=make_run(tmp_path,'run','fql',[dict(step=100,return_mean=1.)],
        aggregate=[dict(candidate_count=None,metrics={'return_mean':1.},checkpoint_steps=[100])])
    if mutation=='extended_budget':
        config=json.loads((directory/'config.json').read_text());config['steps']=200
        (directory/'config.json').write_text(json.dumps(config))
    else:
        with (directory/'metrics.jsonl').open('a') as stream:stream.write(json.dumps(dict(step=101,phase='train'))+'\n')
    record=collect([directory])[0]
    assert not record['final_budget_reached'] and not record['protocol_complete']
    assert selected([record])=={}


def test_standalone_evaluation_artifacts_are_collected_and_match_latest_video_metrics(tmp_path):
    for name,rows in [('standalone',[]),('reevaluated',[dict(step=100,time=1.,return_mean=999.,success=0.)])]:
        directory=make_run(tmp_path,name,'bc',rows,profile='integration_smoke')
        evaluation=directory/'evaluation';evaluation.mkdir()
        (evaluation/'step_000000100.json').write_text(json.dumps(dict(step=100,episodes=1,metrics={'return_mean':3.})))
        # A video sidecar is not another evaluation observation.
        (evaluation/'step_000000100_episode0.json').write_text(json.dumps(dict(step=100,episodes=1,metrics={'return_mean':3.})))
    records=collect([tmp_path]);assert len(records)==2
    assert all(record['final_value']==3 and record['final_budget_reached'] and len(record['rows'])==1 for record in records)
    assert all('time' not in record['rows'][0] for record in records)
    assert all(record['metric']=='return_mean' and 'success' not in record['rows'][0] for record in records)


def test_legacy_pilot_uses_saved_precision_and_missing_protocol_stays_unknown(tmp_path):
    directory=make_run(tmp_path,'pilot','bc',[],profile='native_architecture_integration1000')
    (directory/'evaluation.json').write_text(json.dumps(dict(mean_return=7.,episodes=3,evaluation_seeds=[41,42,43])))
    (directory/'video.json').write_text(json.dumps(dict(evaluation_seed=41,horizon=1000)))
    record=collect([directory])[0]
    assert record['evaluation_protocol']['episodes']==3 and record['evaluation_protocol']['seed']==41
    assert record['evaluation_protocol']['horizon']==1000
    missing=make_run(tmp_path,'unknown','bc',[dict(step=100,return_mean=1.)],profile='integration_smoke')
    unknown=collect([missing])[0]['evaluation_protocol']
    assert unknown['episodes'] is None and unknown['seed'] is None


def test_synchronized_video_cache_verifies_source_bytes_and_rendered_output(tmp_path,monkeypatch):
    import numpy as np
    import imageio.v2 as imageio
    from doublemdp.visualization.comparisons import synchronized_video
    directory=make_run(tmp_path,'run','bc',[dict(step=100,return_mean=1.)],profile='integration_smoke')
    evaluation=directory/'evaluation';evaluation.mkdir();movie=evaluation/'step_000000100_episode0.mp4';movie.write_bytes(b'original source video')
    movie.with_suffix('.json').write_text(json.dumps({'step':100,'selected_episode':0,'lengths':[1],'stride':1}))
    records=collect([directory]);destination=tmp_path/'gallery';destination.mkdir();opened=[]
    class Reader:
        def get_next_data(self):return np.zeros((4,4,3),np.uint8)
        def close(self):pass
    class Writer:
        def __init__(self,path):self.path=Path(path)
        def __enter__(self):return self
        def append_data(self,frame):assert frame.ndim==3
        def __exit__(self,*args):self.path.write_bytes(b'rendered montage')
    def reader(path):opened.append(path);return Reader()
    monkeypatch.setattr(imageio,'get_reader',reader)
    monkeypatch.setattr(imageio,'get_writer',lambda path,**kwargs:Writer(path))
    result=synchronized_video(records,destination)
    assert len(opened)==1
    assert synchronized_video(records,destination)==result and len(opened)==1
    movie.write_bytes(b'changed source video')
    synchronized_video(records,destination);assert len(opened)==2
    result.write_bytes(b'corrupt output')
    synchronized_video(records,destination);assert len(opened)==3


def test_hyperparameter_variants_never_pool_same_or_different_seeds(tmp_path):
    import pytest
    from doublemdp.visualization.comparisons import build
    for second_seed in (0,1):
        root=tmp_path/str(second_seed);root.mkdir()
        make_run(root,'baseline','bc',[dict(step=100,return_mean=1.)],profile='integration_smoke',agent={'hidden_dims':[32,32],'lr':.001})
        make_run(root,'tuned','bc',[dict(step=100,return_mean=2.)],profile='integration_smoke',seed=second_seed,agent={'hidden_dims':[32,32],'lr':.002})
        records=collect([root]);assert len({record['group'] for record in records})==1
        assert len({record['scientific_config_sha256'] for record in records})==2
        with pytest.raises(ValueError,match='multiple scientific configurations'):_independent_runs(records,'bc')
        with pytest.raises(ValueError,match='comparison_id'):selected(records)
        with pytest.raises(ValueError,match='locked configuration'):build([root],tmp_path/f'gallery{second_seed}')
        assert not list((tmp_path/f'gallery{second_seed}').rglob('*.png'))


def test_declared_comparison_ids_split_tuning_and_seed_is_not_a_configuration(tmp_path):
    from doublemdp.visualization.comparisons import _scientific_config
    config=dict(method='bc',agent={'hidden_dims':[32,32]},seed=0,output='/one',steps=100,execution={'allocated_gpu':1},protocol={'training_steps':100,'seeds':[0,1],'sampling':'uniform'})
    alternate={**config,'seed':1,'output':'/two','steps':200,'execution':{'allocated_gpu':3},'protocol':{'training_steps':200,'seeds':[2,3],'sampling':'uniform'}}
    assert _scientific_config(config)==_scientific_config(alternate)
    for name,rate in [('locked',.001),('tuning',.002)]:
        make_run(tmp_path,name,'bc',[dict(step=100,return_mean=1.)],profile='integration_smoke',agent={'lr':rate},comparison_id=name)
    records=collect([tmp_path]);assert len({row['group'] for row in records})==2
    for row in records:assert selected([row])['bc'] is row


def test_evaluation_precision_seed_horizon_and_normalization_split_conditions(tmp_path):
    baseline=dict(profile='integration_smoke',evaluation_seed=12,eval_episodes=100,eval_horizon=500,protocol={'reward_preprocessing':'none'})
    variants=[{}, {'evaluation_seed':13}, {'eval_episodes':50}, {'eval_horizon':250}, {'protocol':{'reward_preprocessing':'subtract1'}}]
    for index,overrides in enumerate(variants):make_run(tmp_path,f'run{index}','bc',[dict(step=100,return_mean=1.)],**(baseline|overrides))
    records=collect([tmp_path]);assert len(records)==len({row['group'] for row in records})==5


def test_corrected_simulator_rng_protocol_never_pools_with_legacy_artifacts(tmp_path):
    for name,protocol in [('old','legacy_seed_only_v1'),('corrected','isolated_all_domains_v2')]:
        run=make_run(tmp_path,name,'bc',[],profile='integration_smoke')
        directory=run/'evaluation';directory.mkdir()
        (directory/'step_000000100.json').write_text(json.dumps(dict(step=100,episodes=2,evaluation_seed=1729,
            metrics={'return_mean':1.},evaluation_rng_protocol=protocol)))
    rows=collect([tmp_path]);assert len({row['group'] for row in rows})==2
    assert sum(row['evaluation_protocol'].get('rng_protocol')=='isolated_all_domains_v2' for row in rows)==1


def test_native_ogbench_releases_and_reward_timing_are_distinct(tmp_path):
    for version,timing in [('1.1.0','successor state'),('1.2.0','current state')]:
        run=make_run(tmp_path,version,'fql',[dict(step=100,success=.5)],aggregate=[dict(candidate_count=None,metrics={'success':.5},checkpoint_steps=[100])])
        (run/'dataset.json').write_text(json.dumps(dict(sha256='same-raw-dataset',benchmark='ogbench',version=version,
            source_commit='actual-source-'+version,reward_timing='current state source dataset labels',evaluation_reward_timing=timing)))
    rows=collect([tmp_path]);assert len({row['group'] for row in rows})==2
    assert {row['evaluation_protocol']['benchmark_identity']['dataset_release'] for row in rows}=={'1.1.0','1.2.0'}
    # A requested release without runtime/data evidence cannot establish the actual release.
    unknown=make_run(tmp_path,'unknown','fql',[dict(step=100,success=.5)],benchmark_protocol={'ogbench_version':'1.1.0'})
    assert collect([unknown])[0]['evaluation_protocol']['benchmark_identity']['dataset_release'] is None


def test_family_companions_preserve_gaussian_deterministic_and_student_types(tmp_path,monkeypatch):
    import doublemdp.visualization.comparisons as module
    records=[]
    for method in ('bc','iql','rebrac','dac','diffusion_ql','idql','qsm_offline_port','bdpo','ifql','fql','qam','qflow','rql','adjointer','fbrac','fac','fin'):
        records.append({'method':method})
    monkeypatch.setattr(module,'curves',lambda *args,**kwargs:None)
    monkeypatch.setattr(module,'toy_panels',lambda *args,**kwargs:None)
    result=module.family_companions(records,tmp_path)
    assert [len(result[name]['methods']) for name in ('simple','diffusion','flow')]==[3,5,19]
    assert result['simple']['actors']['bc']['deployment_parameterization']=='gaussian'
    assert result['simple']['actors']['rebrac']['deployment_parameterization']=='deterministic'
    assert result['flow']['actors']['fql']['deployment_parameterization']=='one_step_noise_conditioned_student'
    assert result['flow']['actors']['adjointer']['deployment_parameterization']=='multistep EMA flow'
    assert result['flow']['actors']['fbrac']['deployment_parameterization']=='multistep flow from Gaussian noise'
    assert result['flow']['actors']['fac']['deployment_parameterization']=='one_step_noise_conditioned_student'
    assert 'ODE' in result['flow']['actors']['fin']['deployment_parameterization']


def test_gallery_links_existing_diagnostic_atlases_and_exports_in_place(tmp_path):
    from doublemdp.visualization.comparisons import related_artifacts
    output=tmp_path/'gallery';output.mkdir();diag=tmp_path/'inner_diagnostics20';atlas=diag/'fql'/'complex_maze2d';atlas.mkdir(parents=True)
    (diag/'index.json').write_text(json.dumps({'records':[{'method':'fql','task':'complex_maze2d','checkpoint_step':20}]}))
    for name in ('native_sampler.png','native_sampler.pdf','diagnostics.json','sampler_traces.npz'):(atlas/name).write_bytes(b'fixture')
    for name in ('complex_maze2d_physical_mc_all13.png','complex_maze2d_physical_mc_all13.pdf'):(diag/name).write_bytes(b'fixture')
    exports=tmp_path/'exports';exports.mkdir();(exports/'results.csv').write_text('result\n1\n')
    markup,counts=related_artifacts(output)
    assert counts=={'linked_method_task_atlases':1,'linked_exports':1}
    assert '../inner_diagnostics20/index.json' in markup and '../exports/results.csv' in markup
    links=json.loads((output/'related_artifacts.json').read_text())
    assert all((output/item['href']).resolve().exists() for item in links['artifacts'])
