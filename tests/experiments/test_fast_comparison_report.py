import csv
import importlib.util
import json
from pathlib import Path

import pytest


spec = importlib.util.spec_from_file_location(
    'fast_comparison_report', Path(__file__).resolve().parents[2] / 'scripts/summarize_fast_comparison.py')
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def job(root, name, seed=0, method='iql', task='toy:navigation3d'):
    config = dict(method=method, task=task, steps=100, seed=seed, profile='controlled_comparison',
                  agent={'hidden_dims': [256, 256], 'learning_rate': .0003}, evaluation_seed=91273)
    config_path = root / 'configs' / (name + '.json')
    output = root / 'runs' / name
    save(config_path, config)
    return dict(id=name, config_path=str(config_path), output=str(output), method=method,
                task=task, seed=seed, suite='toy'), config


def complete(job, config, score, dataset='same'):
    output = Path(job['output'])
    save(output / 'config.json', config)
    save(output / 'status.json', dict(status='complete', step=100, online_interactions=0))
    save(output / 'dataset.json', dict(arrays_sha256=dataset))
    record = dict(step=100, candidate_count=None, episodes=30, checkpoint_sha256='checkpoint',
                  metrics={'success': score, 'return_mean': 3.})
    save(output / 'evaluation_records/step_000000100_candidate_native.json', record)
    save(output / 'protocol_evaluation.json', dict(complete=True, requested_budget=100, completed_steps=100,
         aggregates=[dict(metrics=record['metrics'], checkpoint_steps=[100])], selected_evaluations=[record]))


def test_plan_only_and_no_partial_result_promotion(tmp_path):
    pending, pending_config = job(tmp_path, 'pending')
    paused, paused_config = job(tmp_path, 'paused', method='bc')
    done, done_config = job(tmp_path, 'complete', method='fql')
    unrelated, unrelated_config = job(tmp_path, 'not_in_plan', method='rql')
    complete(done, done_config, .6)
    complete(unrelated, unrelated_config, 1.)
    save(Path(paused['output']) / 'status.json', dict(status='running', step=50, pid=999999999))
    save(Path(paused['output']) / 'evaluation_records/step_000000050_candidate_native.json',
         dict(step=50, episodes=30, checkpoint_sha256='partial', metrics={'success': .9}))
    save(tmp_path / 'launcher_status.json', dict(jobs={'paused': {'state': 'time_limited'}}))
    save(tmp_path / 'plan.json', dict(protocol={'seeds': [0]}, jobs=[pending, paused, done]))
    result = report.summarize(tmp_path / 'plan.json')
    assert result['declared_jobs'] == 3 and result['validated_final_results'] == 1
    assert result['status_counts'] == {'unrun': 1, 'time_limited': 1, 'complete': 1}
    assert not result['all_declared_jobs_complete'] and not result['paper_reproduction']
    rows = {r['job_id']: r for r in csv.DictReader((tmp_path / 'exports/results.csv').open())}
    assert set(rows) == {'pending', 'paused', 'complete'}
    assert rows['pending']['final_score'] == rows['pending']['latest_score'] == ''
    assert rows['paused']['final_score'] == '' and float(rows['paused']['latest_score']) == 90.
    assert rows['complete']['final_score'] == '60.0'
    params = list(csv.DictReader((tmp_path / 'exports/hyperparameters.csv').open()))
    assert params[0]['config.agent.hidden_dims'] == '[256,256]'
    assert params[0]['config.agent.learning_rate'] == '0.0003'
    archives = [json.loads(line) for line in (tmp_path / 'exports/configurations.jsonl').read_text().splitlines()]
    assert archives[0]['planned_config'] == pending_config and archives[0]['effective_config'] is None
    assert archives[2]['effective_config'] == done_config


@pytest.mark.parametrize('alter', ['wrong_budget', 'missing_protocol', 'multiple_candidates', 'missing_score', 'changed_source'])
def test_complete_status_without_matching_final_protocol_is_not_final(tmp_path, alter):
    item, config = job(tmp_path, 'test')
    complete(item, config, .5)
    path = Path(item['output']) / 'protocol_evaluation.json'
    value = json.loads(path.read_text())
    if alter == 'wrong_budget':
        value['requested_budget'] = 99
        save(path, value)
    elif alter == 'multiple_candidates':
        value['aggregates'] *= 2
        save(path, value)
    elif alter == 'missing_score':
        value['aggregates'][0]['metrics'] = {}
        save(path, value)
    elif alter == 'changed_source':
        status = Path(item['output']) / 'status.json'
        save(status, dict(status='complete', step=100, code_changed_during_run=True))
    else:
        path.unlink()
    row, *_ = report.collect_job(item, {}, [])
    assert row['status'] == 'complete_evaluation_unverified'
    assert row['final_score'] is None and row['latest_score'] == 50.


def test_stale_running_pid_and_partial_jsonl_are_reported(tmp_path):
    item, config = job(tmp_path, 'test')
    output = Path(item['output'])
    save(output / 'status.json', dict(status='running', pid=999999999, step=10))
    (output / 'metrics.jsonl').write_text('{"step":15,"phase":"train","critic_loss":1.2}\n{"step":')
    warnings = []
    row, _, _, curves, _, _ = report.collect_job(item, {}, warnings)
    assert row['status'] == 'interrupted' and row['updates'] == 15
    assert row['final_score'] is None and len(curves) == 1 and len(warnings) == 1


def test_aggregate_only_same_task_method_science_and_dataset(tmp_path):
    rows = []
    for name, seed, task, dataset in [('a', 0, 'toy:navigation3d', 'same'),
                                     ('b', 1, 'toy:navigation3d', 'same'),
                                     ('c', 2, 'toy:navigation3d', 'other'),
                                     ('d', 0, 'toy:bandit3d', 'same')]:
        item, config = job(tmp_path, name, seed=seed, task=task)
        complete(item, config, .2 * (seed + 1), dataset=dataset)
        rows.append(report.collect_job(item, {}, [])[0])
    groups = report.aggregate_rows(rows)
    assert len(groups) == 3
    combined = next(g for g in groups if g['n_complete'] == 2)
    assert combined['mean'] == 30. and combined['std'] == pytest.approx(14.1421356237)


def test_no_exports_symlink_or_duplicate_plan_ids(tmp_path):
    item, _ = job(tmp_path, 'test')
    save(tmp_path / 'plan.json', {'jobs': [item, item]})
    with pytest.raises(ValueError, match='Duplicate'):
        report.summarize(tmp_path / 'plan.json')
    save(tmp_path / 'plan.json', {'jobs': [item]})
    destination = tmp_path / 'old_exports'
    destination.mkdir()
    (tmp_path / 'exports').symlink_to(destination, target_is_directory=True)
    with pytest.raises(ValueError, match='symlink'):
        report.summarize(tmp_path / 'plan.json')
    assert not list(destination.iterdir())


def test_incomplete_second_seed_stays_in_declared_aggregate(tmp_path):
    done, config = job(tmp_path, 'done', seed=0)
    pending, _ = job(tmp_path, 'pending', seed=1)
    complete(done, config, .7)
    groups = report.aggregate_rows([report.collect_job(item, {}, [])[0] for item in (done, pending)])
    assert len(groups) == 1
    assert groups[0]['n_complete'] == 1 and groups[0]['n_declared'] == 2
    assert groups[0]['mean'] == 70. and groups[0]['std'] is None
    assert not groups[0]['all_seeds_complete']


def test_gallery_contains_every_planned_run_and_embeds_verified_video(tmp_path):
    import hashlib
    first, config = job(tmp_path, 'first', seed=0)
    second, _ = job(tmp_path, 'second', seed=1)
    complete(first, config, .5)
    path = Path(first['output'])/'evaluation/episode0.mp4'
    path.parent.mkdir(parents=True)
    path.write_bytes(b'video fixture')
    save(path.with_suffix('.json'), dict(video=str(path), video_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                       selected_episode=0, step=100, video_role='representative'))
    save(tmp_path/'plan.json', {'jobs': [first, second]})
    report.summarize(tmp_path/'plan.json')
    html = (tmp_path/'exports/index.html').read_text()
    assert html.count('<article class="experiment"') == 2
    assert '<video controls preload="none"' in html
    assert 'Video not available yet.' in html
    assert 'filter-task' in html and 'filter-method' in html
