"""Array/HDF5 verification in the project runtime, not the user's base Python."""
import argparse
import json
from pathlib import Path


def certify_shards(item):
    import numpy as np
    from .files import sha256
    directory = Path(item['path']).parent / item['dataset']
    train, validation = [], []
    for path in sorted(directory.glob('*.npz')):
        with np.load(path, allow_pickle=False) as arrays:
            count = int(np.sum(1 - arrays['terminals']))
        record = dict(path=str(path), transitions=count, sha256=sha256(path))
        (validation if path.name.endswith('-val.npz') else train).append(record)
    expected = item['spec']['shards']
    if len(train) != expected or len(validation) != expected:
        raise ValueError(f'Expected {expected} train and validation shards')
    if len({row['sha256'] for row in train}) != expected:
        raise ValueError('Duplicate training shard contents')
    total = sum(row['transitions'] for row in train)
    if total < item['spec']['transition_count']:
        raise ValueError('Insufficient transitions for declared large dataset')
    partners = {row['path']: row for row in validation}
    for row in train:
        path = Path(row['path'])
        row['validation_sha256'] = partners[str(path.with_name(path.stem + '-val.npz'))]['sha256']
    Path(item['path']).write_text(json.dumps(dict(source=item['url'], total_transitions=total,
        shards=[r['path'] for r in train], records=train,
        validation_shards=[r['path'] for r in validation], validation_records=validation), indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('resource', help='JSON resource description')
    parser.add_argument('--robomimic-python')
    args = parser.parse_args()
    item = json.loads(args.resource)
    path = Path(item['path'])
    from .files import sha256
    if item['kind'] == 'shards':
        certify_shards(item)
    elif item['kind'] == 'hdf5':
        from doublemdp.benchmarks.preparation import download
        receipt = path.with_suffix(path.suffix + '.download.json')
        if path.exists() and receipt.exists():
            previous = json.loads(receipt.read_text())
            previous_url = previous['url'].replace('http://rail.eecs.berkeley.edu/', 'https://rail.eecs.berkeley.edu/', 1)
            if previous['sha256'] != sha256(path) or previous_url != item['url']:
                raise ValueError('Previously downloaded HDF5 identity changed')
        download(dict(item['spec'], dataset_url=item['url']), path)
        import h5py
        with h5py.File(path, 'r'):
            pass
    elif item['kind'] == 'extract':
        from doublemdp.benchmarks.preparation import extract
        receipt = path.with_suffix(path.suffix + '.preprocessing.json')
        if path.exists():
            previous = json.loads(receipt.read_text())
            if previous['sha256'] != sha256(path) or previous['input_sha256'] != sha256(Path(item['input'])):
                raise ValueError('Existing extraction or its raw source changed')
        else:
            # Interrupted extraction must never leave a partial published HDF5.
            staging = path.with_name('.' + path.stem + '.preparing' + path.suffix)
            staging_receipt = staging.with_suffix(staging.suffix + '.preprocessing.json')
            staging.unlink(missing_ok=True)
            staging_receipt.unlink(missing_ok=True)
            record = extract(item['spec'], item['input'], staging, interpreter=args.robomimic_python)
            record['path'] = str(path)
            receipt.write_text(json.dumps(record, indent=2) + '\n')
            staging.replace(path)
            staging_receipt.unlink(missing_ok=True)
    else:
        raise ValueError(item['kind'])


if __name__ == '__main__':
    main()
