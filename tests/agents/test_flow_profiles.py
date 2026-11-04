"""Scientific identity, task completeness and source-result extraction guards."""
import json,pickle
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]


def test_native_flow_protocols_have_complete_task_rows_and_reference_mapping():
    ledger=json.loads((ROOT/'configs/sources_flow.json').read_text())
    expected={'fql':73,'ifql':73,'qam':50,'qsm_offline_port':50,'qflow':56,'qflow_advanced':50}
    for name,count in expected.items():
        spec=json.loads((ROOT/'configs/methods'/f'{"qflow" if name=="qflow_advanced" else name}.json').read_text())
        if name=='qflow_advanced':spec=spec['variants']['advanced']
        rows=spec['task_overrides'];refs=ledger['methods'][name]['references']
        assert len(rows)==len(refs)==count
        assert set(rows)=={r['task'] for r in refs}
        assert all(r['reported_score'] is not None and r['protocol'] is not None for r in refs)
        assert spec['metadata']['strict_offline'] is True
        for row in rows.values():
            p=row['protocol'];assert p['online_steps']==0 and p['training_steps']>=500000
            assert max(p['evaluation_checkpoints'])==p['training_steps']
            assert p['seed_count'] in (4,8,12)
        if name in ('qam','qsm_offline_port'):
            for task,row in rows.items():
                assert row['agent']['horizon_length']==(1 if 'maze' in task else 5)
                assert row['protocol']['evaluation_checkpoints']==[1000000]
                assert len(row['protocol']['seeds'])==12
                if 'quadruple' in task or '4x4' in task:assert row['data']['dataset_scale']=='100m'
    for name in ('fql','ifql'):
        for r in ledger['methods'][name]['references']:
            if r['task'].startswith(('pen-','door-','hammer-','relocate-')):
                assert r['metric']=='d4rl_normalized_return_percent'


def test_qam_qsm_references_extract_only_offline_checkpoint_from_corrected_release():
    ledger=json.loads((ROOT/'configs/sources_flow.json').read_text())
    source=pickle.load(open(ROOT/'third_party/qam/exp_data/qam-exp-data.pkl','rb'))
    for name in ['qam','qsm_offline_port']:
        for r in ledger['methods'][name]['references']:
            assert r['row']==19 and r['step']==1000000
            expected=source[tuple(r['source_key'])][19]*100
            np.testing.assert_array_equal(r['seed_scores_percent'],expected)
            np.testing.assert_allclose(r['reported_score'],expected.mean(),atol=1e-12)
    assert ledger['sources']['qam']['qsm_fix_commit']=='73135abd90e1b76944d68294314f2704c40725f0'


def test_paper_and_public_qflow_time_and_width_settings_remain_distinct():
    d=json.loads((ROOT/'configs/methods/qflow.json').read_text())
    assert d['agent']['use_time_embed'] and not d['source_code_defaults']['use_time_embed']
    assert d['agent']['time_embed_dim']==16
    assert d['variants']['advanced']['agent']['time_embed_dim']==64
    assert d['metadata']['candidate_count']==1  # unused num_samples32 is not deployment32
    for task,row in d['task_overrides'].items():
        if '-v2' in task:
            assert row['agent']['value_hidden_dims']==[256]*4
            assert row['agent']['inner_hidden_dims']==[512]*4


def test_native_ogbench_dataset_scale_is_part_of_task_identity():
    """An identical task suffix must not turn a 100M alternate into a 1M result."""
    ledger=json.loads((ROOT/'configs/sources_flow.json').read_text())
    for name,expected_count in [('fql',55),('ifql',55),('qflow',50)]:
        spec=json.loads((ROOT/'configs/methods'/f'{name}.json').read_text())
        rows={task:row for task,row in spec['task_overrides'].items() if 'dataset_scale' in row['data']}
        assert len(rows)==expected_count
        assert all(row['data']['dataset_scale']=='1m' for row in rows.values())
        refs={row['task']:row for row in ledger['methods'][name]['references']}
        assert all(refs[task]['dataset_scale']=='1m' for task in rows)
    advanced=json.loads((ROOT/'configs/methods/qflow.json').read_text())['variants']['advanced']
    for task,row in advanced['task_overrides'].items():
        expected='100m' if 'quadruple' in task or '4x4' in task else '1m'
        assert row['data']['dataset_scale']==expected
