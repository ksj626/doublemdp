"""The FBRAC registry resolves the author's own settings and stays backend-lazy."""
import ast
import pytest

from doublemdp.experiments.configuration import resolve_config
from doublemdp.experiments.planning import resolved_configuration
from doublemdp.registry import method_spec, ROOT


def test_domain_coefficients_match_pinned_author_reproduction_script():
    tree = ast.parse((ROOT/'third_party/qam/experiments/reproduce.py').read_text())
    assignment = next(n for n in tree.body if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == 'agent_params' for t in n.targets))
    field = next(kw.value for kw in assignment.value.keywords if kw.arg == 'FBRAC')
    settings = {ast.literal_eval(k): {kw.arg: ast.literal_eval(kw.value) for kw in v.keywords}
                for k, v in zip(field.keys, field.values)}
    spec = method_spec('fbrac')
    assert len(spec['task_overrides']) == 50
    for task, row in spec['task_overrides'].items():
        domain = task.split('-singletask-task')[0]
        if domain in ('scene-play', 'puzzle-3x3-play', 'puzzle-4x4-play'):
            domain += '-sparse'
        assert row['agent']['alpha'] == settings[domain]['alpha']
        locomotion = 'maze-' in domain
        assert row['agent']['horizon_length'] == (1 if locomotion else 5)
        assert row['agent']['action_chunking']
        assert row['agent']['rho'] == (0 if 'humanoid' in domain else .5)
        assert row['agent']['discount'] == (.995 if 'humanoid' in domain or 'giant' in domain else .99)
        assert row['data']['dataset_scale'] == ('100m' if '4x4' in domain or 'quadruple' in domain else '1m')


def test_native_and_controlled_settings_keep_algorithm_and_sampling_identities():
    task = 'ogbench:scene-play-singletask-task2-v0'
    native = resolve_config('fbrac', task, 'native_reproduction')['config']
    assert native['agent']['alpha'] == 100
    assert native['agent']['horizon_length'] == 5
    assert native['protocol']['training_steps'] == 1000000
    assert native['protocol']['evaluation_at_first_update'] is False
    assert native['protocol']['online_steps'] == 0
    assert native['protocol']['reward_preprocessing'] == 'negative_indicator'
    assert native['reference']['score'] is None
    assert native['metadata']['source_variant'] == 'qam_fbrac_official_code'
    common = resolved_configuration('fbrac', task, action_chunk_length=5,
        settings=[('agent.alpha', 3), ('agent.flow_steps', 8)])['config']
    assert common['agent']['alpha'] == 3 and common['agent']['flow_steps'] == 8
    assert common['agent']['horizon_length'] == 1
    assert common['agent']['discount'] == pytest.approx(.99**5)
    assert common['action_chunk_port']['horizon'] == 5
    assert 'fql_alpha' not in common['agent'] and 'inv_temp' not in common['agent']


def test_fin_transfers_only_rql_alpha_for_every_registered_task():
    from doublemdp.registry import resolved_agent_config
    for task, row in method_spec('fin')['task_overrides'].items():
        direct = resolved_agent_config('fin', {}, task)
        identifier = 'ogbench:' + (task.replace('-singletask-', '-100m-singletask-')
                                  if row.get('data', {}).get('dataset_scale') == '100m' else task)
        for profile in ('native_reproduction', 'controlled_comparison'):
            result = resolve_config('fin', identifier, profile)
            fin = result['config']['agent']
            rql = resolve_config('rql', identifier, profile)['config']['agent']
            fbrac = resolve_config('fbrac', identifier, profile)['config']['agent']
            assert fin['alpha'] == direct['alpha'] == rql['alpha']
            assert {k: v for k, v in fin.items() if k not in ('agent_name', 'alpha', 'bootstrap_chain')} == {
                k: v for k, v in fbrac.items() if k not in ('agent_name', 'alpha')}
            provenance = next(row for row in result['provenance'] if row['parameter'] == 'agent.alpha')
            assert provenance['source'] == 'configs/methods/rql.json'
            assert 'not a published fin' in provenance['reason']
    fallback = resolve_config('fin', 'ogbench:pointmaze-medium-navigate-singletask-task1-v0')['config']
    assert fallback['agent']['alpha'] == 1
    explicit = resolved_configuration('fin', 'ogbench:scene-play-singletask-task2-v0',
        settings=[('agent.alpha', 7.)])
    assert explicit['config']['agent']['alpha'] == 7
    assert next(p for p in explicit['provenance'] if p['parameter'] == 'agent.alpha')['priority'] == 1000
