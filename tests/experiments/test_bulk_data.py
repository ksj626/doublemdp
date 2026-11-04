"""Suite selection deduplicates assets and cannot claim incomplete data is ready."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from doublemdp.experiments import datasets
from doublemdp.experiments.data_catalog import resources
from doublemdp.experiments.dataset_worker import certify_shards
from doublemdp.experiments.planning import dataset_for


def test_task_goal_aliases_share_one_train_validation_pair(tmp_path):
    tasks = ['ogbench:pointmaze-medium-navigate-singletask-task1-v0',
             'ogbench:pointmaze-medium-navigate-singletask-task2-v0',
             'ogbench:pointmaze-medium-navigate-oraclerep-v0']
    plan = resources(root=tmp_path, tasks=tasks, validation=True)
    assert len(plan) == 2
    train = next(item for item in plan if item['spec_ids'])
    assert set(train['spec_ids']) == set(tasks)
    assert train['url'].endswith('/pointmaze-medium-navigate-v0.npz')
    Path(train['path']).parent.mkdir()
    Path(train['path']).write_bytes(b'file')
    assert dataset_for(tasks[-1], tmp_path, {}) == Path(train['path'])


def test_suite_selection_includes_all_datasets_and_explicit_filters(tmp_path):
    all_data = resources(root=tmp_path, suites=['ogbench', 'toy'], validation=True)
    assert len({item['url'] for item in all_data if item['url']}) == sum(bool(item['url']) for item in all_data)
    assert len([item for item in all_data if item['kind'] == 'shards']) == 11
    assert len([item for item in all_data if item['kind'] == 'toy']) == 3
    filtered = resources(root=tmp_path, suites=['ogbench', 'toy'], validation=True,
                         modality='state', exclude_100m=True)
    assert all(item['spec']['modality'] == 'state' and item['kind'] != 'shards' for item in filtered)
    # 47 distinct state sources support many more task and oracle-goal IDs.
    assert len([item for item in filtered if item['kind'] == 'npz']) == 94


def test_extraction_includes_raw_dependency_and_missing_releases_are_explicit(tmp_path):
    plan = resources(root=tmp_path, tasks=['robomimic:lift/ph/image'])
    extracted = next(row for row in plan if row['kind'] == 'extract')
    raw = next(row for row in plan if row['kind'] == 'hdf5')
    assert extracted['depends_on'] == raw['id'] and extracted['input'] == raw['path']
    assert Path(extracted['path']).parent == Path(raw['path']).parent
    unavailable = resources(root=tmp_path, suites=['d4rl'])
    assert any(row['kind'] == 'unavailable' and row['reason'] for row in unavailable)


def test_partial_failure_records_successful_resources_and_retry(tmp_path, monkeypatch):
    args = SimpleNamespace(data_root=tmp_path, conda_root=None, extract=False, file_workers=1)
    monkeypatch.setattr(datasets, 'load_runtimes', lambda **kwargs: {})
    items = [dict(id=str(i), kind='npz', suite='ogbench', path=str(tmp_path / f'{i}.npz'),
                  spec_ids=[f'ogbench:task{i}']) for i in range(2)]
    failures = {0}

    def prepare(item, *args):
        if int(item['id']) in failures:
            raise IOError('connection interrupted')
        Path(item['path']).write_bytes(b'fixed-data')
        return {'sha256': 'verified', 'bytes': 10}

    monkeypatch.setattr(datasets, 'prepare', prepare)
    assert datasets.execute(items, args) == 2
    status = json.loads((tmp_path / 'preparation.json').read_text())
    assert status['counts'] == {'failed': 1, 'complete': 1}
    catalog = json.loads((tmp_path / 'catalog.json').read_text())
    assert set(catalog['datasets']) == {'ogbench:task1'}
    failures.clear()
    assert datasets.execute(items, args) == 0
    assert dataset_for('ogbench:task0', tmp_path, {}) == tmp_path / '0.npz'


def test_sharded_manifest_requires_every_validation_partner(tmp_path):
    directory = tmp_path / 'large'
    directory.mkdir()
    for index, name in enumerate(('a', 'a-val', 'b')):
        np.savez(directory / f'{name}.npz', terminals=[0, 0, 0, 1], observations=[index])
    item = dict(dataset='large', path=str(tmp_path / 'large.shards.json'), url='https://example.test/large/',
                spec={'shards': 2, 'transition_count': 6})
    with pytest.raises(ValueError, match='train and validation'):
        certify_shards(item)
    np.savez(directory / 'b-val.npz', terminals=[0, 0, 0, 1], observations=[3])
    certify_shards(item)
    manifest = json.loads(Path(item['path']).read_text())
    assert manifest['total_transitions'] == 6
    assert all(record['validation_sha256'] for record in manifest['records'])


def test_dry_run_does_not_download_or_create_data_root(tmp_path, monkeypatch):
    monkeypatch.setattr(datasets, 'execute', lambda *args: pytest.fail('dry run must not execute'))
    root = tmp_path / 'absent'
    assert datasets.main(['--suites', 'ogbench', 'toy', '--exclude-100m', '--dry-run', '--data-root', str(root)]) == 0
    assert not root.exists()


def test_hdf5_download_reuses_verified_bytes_and_rejects_changes(tmp_path, monkeypatch):
    import h5py
    import io
    import sys
    import urllib.request
    from doublemdp.experiments.dataset_worker import main
    source = tmp_path / 'source.hdf5'
    with h5py.File(source, 'w') as file:
        file['observations'] = [[0., 1.]]
    payload = source.read_bytes()
    requests = []

    def response(url, **kwargs):
        requests.append(url)
        stream = io.BytesIO(payload)
        stream.headers = {'Content-Length': str(len(payload))}
        return stream

    monkeypatch.setattr(urllib.request, 'urlopen', response)
    target = tmp_path / 'download.hdf5'
    item = dict(kind='hdf5', path=str(target), url='https://example.test/data.hdf5',
                spec={'id': 'example', 'source_commit': 'pinned'})
    monkeypatch.setattr(sys, 'argv', ['worker', json.dumps(item)])
    main()
    main()
    assert requests == [item['url']]
    assert target.read_bytes() == payload
    target.write_bytes(b'changed')
    with pytest.raises(ValueError, match='identity changed'):
        main()


def test_failed_extraction_is_not_published_and_can_retry(tmp_path, monkeypatch):
    import sys
    from doublemdp.benchmarks import preparation
    from doublemdp.experiments.dataset_worker import main
    from doublemdp.experiments.files import sha256
    raw = tmp_path / 'raw.hdf5'
    raw.write_bytes(b'fixed source')
    target = tmp_path / 'image.hdf5'
    item = dict(kind='extract', path=str(target), input=str(raw), spec={})
    monkeypatch.setattr(sys, 'argv', ['worker', json.dumps(item)])
    calls = []

    def extract(spec, source, destination, **kwargs):
        calls.append(destination)
        destination.write_bytes(b'partial')
        if len(calls) == 1:
            raise RuntimeError('interrupted extraction')
        destination.write_bytes(b'complete')
        return dict(path=str(destination), sha256=sha256(destination), input_sha256=sha256(raw))

    monkeypatch.setattr(preparation, 'extract', extract)
    with pytest.raises(RuntimeError, match='interrupted'):
        main()
    assert not target.exists()
    main()
    main()
    assert target.read_bytes() == b'complete' and len(calls) == 2
