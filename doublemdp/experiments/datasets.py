"""Prepare fixed datasets by suite or task, with durable per-resource progress."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import re
import subprocess
import urllib.request
import zipfile

from doublemdp.registry import ROOT
from doublemdp.runtime.environments import interpreter, load_runtimes, worker_environment
from .data_catalog import SUITES, resources
from .download import download
from .files import sha256


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def prepare_toy(item, args, runtimes):
    python = interpreter('jax', runtimes)
    name, output = item['dataset'], Path(item['path'])
    request = dict(task=name, seed=args.seed, count=args.count or (50000 if name == 'bandit3d' else 100),
                   condition=args.condition, stages=args.stages, overlap_steps=args.overlap_steps)
    receipt = output.with_suffix('.request.json')
    if output.exists():
        if not receipt.exists() or json.loads(receipt.read_text()) != request:
            raise ValueError(f'{output} exists with different/unknown generation settings; choose a new --data-root')
        metadata = json.loads(output.with_suffix('.json').read_text())
        if sha256(output) != metadata['file_sha256']:
            raise ValueError(f'Toy data changed: {output}')
        return
    command = [python, '-m', 'doublemdp.toys.datasets', name, '--output', str(output)]
    for key in ('seed', 'count', 'condition', 'stages', 'overlap_steps'):
        command += ['--' + key.replace('_', '-'), str(request[key])]
    subprocess.run(command, cwd=ROOT, check=True,
                   env=worker_environment(python, 'cpu', ROOT, runtimes=runtimes))
    write_json(receipt, request)


def prepare(item, args, runtimes):
    path = Path(item['path'])
    if item['kind'] == 'toy':
        prepare_toy(item, args, runtimes)
    elif item['kind'] == 'npz':
        download(item['url'], path, workers=args.workers)
        if not zipfile.is_zipfile(path):
            raise ValueError(f'Invalid NPZ archive: {path}')
    else:
        if item['kind'] == 'shards':
            with urllib.request.urlopen(item['url'], timeout=60) as response:
                listing = response.read().decode()
            names = sorted(set(re.findall(r'href="([A-Za-z0-9_.-]+\.npz)"', listing)))
            train = [name for name in names if not name.endswith('-val.npz')]
            expected = item['spec']['shards']
            if len(train) != expected or len(names) != 2 * expected:
                raise ValueError(f'Expected {expected} train/validation pairs in {item["url"]}')
            # The sharded source requires validation partners even when a caller
            # does not request validation files for ordinary datasets.
            directory = path.parent / item['dataset']
            for name in names:
                download(item['url'] + name, directory / name, workers=args.workers)
        python = interpreter('jax', runtimes)
        command = [python, '-m', 'doublemdp.experiments.dataset_worker', json.dumps(item)]
        if item['kind'] == 'extract':
            command += ['--robomimic-python', interpreter('robomimic', runtimes)]
        subprocess.run(command, cwd=ROOT, check=True,
                       env=worker_environment(python, 'cpu', ROOT, runtimes=runtimes))
    return dict(sha256=sha256(path), bytes=path.stat().st_size)


def execute(items, args):
    root = args.data_root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / '.preparation.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise RuntimeError('A data preparation process already owns this data root')
    try:
        runtimes = load_runtimes(conda_root=args.conda_root)
        manifest = dict(created_at_utc=datetime.now(timezone.utc).isoformat(),
                        resources=[dict(item, status='pending') for item in items])
        catalog_path = root / 'catalog.json'
        catalog = json.loads(catalog_path.read_text()) if catalog_path.exists() else {'datasets': {}}
        by_id = {item['id']: item for item in manifest['resources']}

        def save():
            manifest['counts'] = dict(Counter(row['status'] for row in manifest['resources']))
            write_json(root / 'preparation.json', manifest)
            write_json(catalog_path, catalog)

        def run_phase(phase):
            pending = []
            for item in phase:
                reason = item.get('reason') if item['kind'] == 'unavailable' else None
                if item['kind'] == 'extract':
                    if not args.extract:
                        reason = 'Requires official Robomimic extraction; rerun with --extract after setup --runtimes robomimic'
                    elif by_id[item['depends_on']]['status'] != 'complete':
                        reason = 'Raw source dataset was not prepared successfully'
                if reason:
                    item.update(status='blocked', error=reason)
                else:
                    item['status'] = 'running'
                    pending.append(item)
            save()
            with ThreadPoolExecutor(max_workers=args.file_workers) as pool:
                futures = {pool.submit(prepare, item, args, runtimes): item for item in pending}
                for future in as_completed(futures):
                    item = futures[future]
                    try:
                        result = future.result()
                        item.update(status='complete', **result)
                        for spec_id in item['spec_ids']:
                            catalog['datasets'][spec_id] = dict(path=item['path'], resource_id=item['id'], **result)
                        print(f'complete: {item["path"]}', flush=True)
                    except Exception as error:
                        item.update(status='failed', error=str(error))
                        for spec_id in item['spec_ids']:
                            if catalog['datasets'].get(spec_id, {}).get('resource_id') == item['id']:
                                catalog['datasets'].pop(spec_id)
                        print(f'failed: {item["path"]}: {error}', flush=True)
                    save()
        run_phase([item for item in by_id.values() if item['kind'] != 'extract'])
        run_phase([item for item in by_id.values() if item['kind'] == 'extract'])
        print(json.dumps(dict(counts=manifest['counts'], progress=str(root / 'preparation.json'),
                              catalog=str(catalog_path)), indent=2))
        return 0 if all(row['status'] == 'complete' for row in by_id.values()) else 2
    finally:
        lock.close()


def main(argv=None):
    parser = argparse.ArgumentParser(prog='doublemdp data', description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument('--tasks', nargs='+', help='Optional exact task IDs')
    selection.add_argument('--suites', '--suite', nargs='+', choices=SUITES, help='All datasets in the selected suites')
    selection.add_argument('--all', action='store_true', help='All four suites, including images and 100M datasets')
    parser.add_argument('--data-root', type=Path, default=Path.home() / 'doublemdp_outputs/datasets')
    parser.add_argument('--modality', choices=['all', 'state', 'image'], default='all')
    parser.add_argument('--exclude-100m', action='store_true', help='Explicitly omit the large OGBench releases')
    parser.add_argument('--dry-run', action='store_true', help='Show scope without downloads, writes, or conda imports')
    parser.add_argument('--extract', action='store_true', help='Also run required official Robomimic extraction')
    parser.add_argument('--seed', type=int, default=20261102)
    parser.add_argument('--count', type=int, help='Toy trajectories or bandit samples; defaults 100 / 50000')
    parser.add_argument('--condition', choices=['mixed_quality', 'stitching_supported', 'detour_supported_gap', 'disconnected_support_control'], default='stitching_supported')
    parser.add_argument('--stages', type=int, default=3)
    parser.add_argument('--overlap-steps', type=int, default=6)
    parser.add_argument('--workers', type=int, default=4, help='HTTP range workers per OGBench file')
    parser.add_argument('--file-workers', type=int, default=2, help='Concurrent dataset resources')
    parser.add_argument('--validation', action='store_true', help='Also download ordinary OGBench validation files; always included for 100M')
    parser.add_argument('--conda-root', type=Path)
    args = parser.parse_args(argv)
    if min(args.workers, args.file_workers, args.stages) < 1 or args.count is not None and args.count < 1:
        parser.error('worker counts, stages, and count must be positive')
    items = resources(root=args.data_root, tasks=args.tasks or (), suites=SUITES if args.all else args.suites or (),
                      validation=args.validation, modality=args.modality, exclude_100m=args.exclude_100m)
    if not items:
        parser.error('No datasets match the selection')
    print(json.dumps(dict(unique_resources=len(items), by_suite=dict(Counter(row['suite'] for row in items)),
        by_kind=dict(Counter(row['kind'] for row in items)),
        unavailable=[dict(spec_ids=row['spec_ids'], reason=row['reason']) for row in items if row['kind'] == 'unavailable'],
        validation_partners_required_for_100m=True), indent=2), flush=True)
    if args.dry_run:
        return 0
    return execute(items, args)
