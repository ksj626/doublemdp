"""User-facing grid semantics, immutable plans, and runtime isolation."""
import json
from pathlib import Path
import sys

import pytest

from doublemdp.cli import main
from doublemdp.experiments.planning import build_study, resolved_configuration
from doublemdp.experiments.storage import write_plan
from doublemdp.reporting.study import summarize, render_html
from doublemdp.runtime.environments import worker_environment


def inputs(tmp_path):
    data = tmp_path / 'datasets/toys'
    data.mkdir(parents=True)
    for name in ('navigation3d', 'bandit3d'):
        (data / f'{name}.npz').write_bytes(name.encode())
    prefix = Path(sys.executable).parent.parent
    runtimes = {name: str(prefix) for name in ('jax', 'torch', 'ogbench110', 'robomimic', 'legacy')}
    return dict(study_root=tmp_path / 'study', tasks=['toy:navigation3d', 'toy:bandit3d'],
        methods=['bc', 'rql'], seeds=[0, 1], runtimes=runtimes, data_root=data.parent,
        base=dict(steps=12, batch_size=8, eval_episodes=1, eval_interval=12),
        axes=['action_chunk_length=[1,3]'])


def test_cartesian_grid_saves_distinct_configs_and_keeps_bandits_single_step(tmp_path):
    options = inputs(tmp_path)
    plan, artifacts = build_study(**options)
    assert len(plan['jobs']) == 12  # Equivalent bandit H variants collapse.
    assert len({job['output'] for job in plan['jobs']}) == 12
    for job in plan['jobs']:
        cfg = artifacts[Path(job['config_path'])]
        h = 1 if job['task'] == 'toy:bandit3d' else job['grid']['action_chunk_length']
        assert cfg['metadata']['action_chunk_length'] == h
        assert cfg['protocol']['training_steps'] == cfg['steps'] == 12
        assert cfg['data']['id'] == ''
        if h > 1:
            assert cfg['agent'].get('h', 1) == 1
            chunk = cfg['action_chunk_port']
            assert chunk['macro_discount'] == pytest.approx(chunk['primitive_discount'] ** h)
    write_plan(plan, artifacts)
    assert write_plan(*build_study(**options)) == plan
    # Inspect a pending study through the same exporter used by the launcher.
    summary = summarize(tmp_path / 'study/plan.json')
    assert summary['declared_jobs'] == 12
    assert summary['validated_final_results'] == 0
    assert 'action_chunk_length=3' in (tmp_path / 'study/exports/index.html').read_text()


def test_existing_study_rejects_config_and_dataset_changes(tmp_path):
    options = inputs(tmp_path)
    write_plan(*build_study(**options))
    changed = {**options, 'settings': ['batch_size=16']}
    with pytest.raises(ValueError, match='different settings'):
        write_plan(*build_study(**changed))
    (tmp_path / 'datasets/toys/navigation3d.npz').write_bytes(b'changed dataset')
    with pytest.raises(ValueError, match='dataset or task'):
        write_plan(*build_study(**options))


@pytest.mark.parametrize('include_fin', [True, False])
def test_bootstrap_chain_grid_only_expands_fin_and_preserves_other_jobs(tmp_path, include_fin):
    from doublemdp.registry import METHODS
    options = inputs(tmp_path)
    options['methods'] = [method for method in METHODS if include_fin or method != 'fin']
    baseline, baseline_artifacts = build_study(**options)
    plan, artifacts = build_study(**{**options,
        'axes': options['axes'] + ['agent.bootstrap_chain=["ode","sde"]']})
    unchanged = {job['id']: job for job in baseline['jobs'] if job['method'] != 'fin'}
    observed = {job['id']: job for job in plan['jobs'] if job['method'] != 'fin'}
    assert observed == unchanged  # Includes hashes, paths, labels and other axes.
    for job in observed.values():
        path = Path(job['config_path'])
        assert artifacts[path] == baseline_artifacts[path]
        assert 'agent.bootstrap_chain' not in job['grid']
        if job['method'] == 'shourcut':
            assert artifacts[path]['agent']['bootstrap_chain'] == 'sde'
        else:
            assert 'bootstrap_chain' not in artifacts[path]['agent']
    fin_jobs = [job for job in plan['jobs'] if job['method'] == 'fin']
    assert len(fin_jobs) == (12 if include_fin else 0)  # Two tasks/seeds; bandit H collapses.
    assert len({job['output'] for job in plan['jobs']}) == len(plan['jobs'])
    for job in fin_jobs:
        assert artifacts[Path(job['config_path'])]['agent']['bootstrap_chain'] == job['grid']['agent.bootstrap_chain']
    if include_fin:
        assert {job['grid']['agent.bootstrap_chain'] for job in fin_jobs} == {'ode', 'sde'}


def test_override_precedence_schedule_and_typos():
    cfg = resolved_configuration('rql', 'toy:navigation3d', base={'steps': 12},
        settings=[('steps', 20), ('agent.lr', .001)], action_chunk_length=3)['config']
    assert cfg['steps'] == cfg['protocol']['training_steps'] == 20
    assert cfg['agent']['lr'] == .001
    assert cfg['agent']['discount'] == pytest.approx(.99 ** 3)
    with pytest.raises(ValueError, match='Unknown configuration key'):
        resolved_configuration('bc', 'toy:navigation3d', settings=[('agent.lrr', 1e-3)])
    with pytest.raises(ValueError, match='Use --agents'):
        resolved_configuration('bc', 'toy:navigation3d', settings=[('method', 'iql')])
    with pytest.raises(ValueError, match='native_reproduction'):
        resolved_configuration('rql', 'toy:navigation3d', action_chunk_length=3, chunk_mode='native')


def test_cpu_worker_environment_is_child_local(monkeypatch, tmp_path):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '7')
    import os
    runtimes = {name: str(tmp_path / name) for name in ('jax', 'torch', 'ogbench110', 'robomimic', 'legacy')}
    env = worker_environment(sys.executable, 'cpu', tmp_path, runtimes=runtimes)
    assert env['CUDA_VISIBLE_DEVICES'] == '' and env['JAX_PLATFORMS'] == 'cpu'
    assert env['DOUBLEMDP_LEGACY_ENV'] == runtimes['legacy']
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '7'


def test_cli_config_exposes_nested_controls_without_backend_import(capsys):
    assert main(['config', '--agent', 'rql', '--task', 'toy:navigation3d',
        '--action-chunk-length', '5', '--set', 'agent.flow_steps=4', '--flat']) == 0
    cfg = json.loads(capsys.readouterr().out)
    assert cfg['agent.flow_steps'] == 4 and cfg['action_chunk_port.horizon'] == 5


def test_grid_curves_never_join_different_configurations():
    rows = [dict(job_id=f'j{i}', task='toy:bandit3d', method='bc', seed=0,
        variant_label=f'bc [agent.lr={lr}]', action_chunk_length=1, status='pending',
        updates=1, requested_updates=2, final_score=None, final_result_validated=False,
        metric='raw_return') for i, lr in enumerate((.001, .01))]
    records = [dict(job_id=f'j{i}', step=1, metrics={'return_mean': score})
               for i, score in enumerate((1., 2.))]
    html = render_html(dict(generated_at_kst='now', status_counts={'pending': 2}), rows, records, [], Path('/tmp'))
    assert html.count('<polyline ') == 2
    assert 'bc [agent.lr=0.001]' in html and 'bc [agent.lr=0.01]' in html


def test_auto_gpu_selection_respects_existing_allocation(tmp_path, monkeypatch):
    from argparse import Namespace
    from doublemdp.cli import launch
    from doublemdp.experiments import launcher
    import subprocess
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '2,5')
    monkeypatch.setattr(subprocess, 'check_output', lambda *a, **k: '0\n1\n2\n3\n4\n5\n')
    calls = []
    monkeypatch.setattr(launcher, 'main', lambda argv: calls.append(argv) or 0)
    plan = tmp_path / 'plan.json'
    plan.write_text('{}')
    launch(Namespace(gpus='auto', grace_seconds=120, retry_failed=False), plan)
    assert calls[0][calls[0].index('--gpus') + 1] == '2,5'
    assert '--hours' not in calls[0]


def test_dataset_size_cli_cartesian_axis_and_validation(tmp_path, monkeypatch):
    options = inputs(tmp_path)
    monkeypatch.setattr('doublemdp.runtime.environments.load_runtimes', lambda **kwargs: options['runtimes'])
    argv = ['sweep', '--study', str(options['study_root']), '--tasks', 'toy:navigation3d',
            '--agents', 'fin', 'rql', '--seeds', '0', '1', '--data-root', str(options['data_root']),
            '--grid', 'dataset_subset.percent=[100,50,25,10]', '--dataset-seed', '41',
            '--grid', 'agent.bootstrap_chain=["ode","sde"]',
            '--dataset-sampling', 'uniform', '--prepare-only']
    assert main(argv) == 0
    plan = json.loads((options['study_root']/'plan.json').read_text())
    assert len(plan['jobs']) == 24  # Dataset sizes combine with the FIN-only chain axis.
    assert len({job['output'] for job in plan['jobs']}) == 24
    for job in plan['jobs']:
        cfg = json.loads(Path(job['config_path']).read_text())
        assert cfg['dataset_subset'] == dict(percent=job['grid']['dataset_subset.percent'], seed=41, strategy='uniform')
    with pytest.raises(SystemExit):
        main(['config', '--agent', 'fin', '--task', 'toy:navigation3d', '--dataset-size', '0'])


@pytest.mark.parametrize('mechanism', ['flag', 'set', 'config'])
def test_single_dataset_size_keeps_the_existing_grid(tmp_path, monkeypatch, mechanism):
    options = inputs(tmp_path)
    monkeypatch.setattr('doublemdp.runtime.environments.load_runtimes', lambda **kwargs: options['runtimes'])
    overrides = tmp_path/'overrides.json'
    overrides.write_text(json.dumps(dict(dataset_subset=dict(percent=25))))
    setting = {'flag': ['--dataset-size', '25'], 'set': ['--set', 'dataset_subset.percent=25'],
               'config': ['--config', str(overrides)]}[mechanism]
    assert main(['sweep', '--study', str(options['study_root']), '--tasks', 'toy:navigation3d',
                 '--agents', 'fin', '--seeds', '0', '--data-root', str(options['data_root']),
                 '--grid', 'agent.bootstrap_chain=["ode","sde"]', '--prepare-only', *setting]) == 0
    plan = json.loads((options['study_root']/'plan.json').read_text())
    assert len(plan['jobs']) == 2
    for job in plan['jobs']:
        assert set(job['grid']) == {'agent.bootstrap_chain'}
        assert json.loads(Path(job['config_path']).read_text())['dataset_subset']['percent'] == 25
