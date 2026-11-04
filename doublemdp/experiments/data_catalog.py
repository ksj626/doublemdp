"""Plan unique physical datasets, separately from task and goal registrations."""
from copy import deepcopy
import hashlib
from pathlib import Path

from doublemdp.benchmarks.inventory import inventory, resolve
from .planning import canonical_task

SUITES = ('ogbench', 'toy', 'd4rl', 'robomimic')
TOYS = ('complex_maze2d', 'navigation3d', 'bandit3d')


def resources(*, root, tasks=(), suites=(), validation=False, modality='all', exclude_100m=False):
    root = Path(root).expanduser().resolve()
    all_rows = inventory()
    selected = [row for row in all_rows if row['benchmark'] in suites]
    if 'toy' in suites:
        selected += [dict(id='toy:' + name, benchmark='toy', dataset=name, modality='state') for name in TOYS]
    for task in tasks:
        task = canonical_task(task)
        if task.startswith('toy:'):
            name = task.split(':', 1)[1]
            if name not in TOYS:
                raise ValueError(f'Unknown toy: {name}')
            selected.append(dict(id=task, benchmark='toy', dataset=name, modality='state'))
        else:
            selected.append(resolve(task))
    planned = {}

    def add(row, dependency=False):
        suite = row['benchmark']
        url = row.get('dataset_url')
        if url and url.startswith('http://rail.eecs.berkeley.edu/'):
            url = 'https://' + url[len('http://'):]
        if suite == 'toy':
            kind, path = 'toy', root / 'toys' / (row['dataset'] + '.npz')
        elif suite == 'ogbench':
            kind = 'shards' if row.get('shards', 1) > 1 else 'npz'
            path = root / 'ogbench' / (row['dataset'] + ('.shards.json' if kind == 'shards' else '.npz'))
        else:
            kind = 'hdf5' if url else 'extract' if row.get('extraction') else 'unavailable'
            # Prefer one stable filename for aliases of the same URL.
            peers = [r for r in all_rows if r['benchmark'] == suite and url and
                     r.get('dataset_url', '') and r['dataset_url'].replace('http://', 'https://', 1) == url]
            owner = min(peers, key=lambda r: (r.get('role') == 'render_alias', r['id'])) if peers else row
            path = root / suite / (owner['id'].split(':', 1)[1].replace('/', '_') + '.hdf5')
        key = url or row['id']
        if key in planned:
            if row['id'] not in planned[key]['spec_ids']:
                planned[key]['spec_ids'].append(row['id'])
            return planned[key]
        item = dict(id=hashlib.sha256(key.encode()).hexdigest()[:16], kind=kind, suite=suite,
                    dataset=row['dataset'], path=str(path), url=url, spec_ids=[row['id']],
                    spec=deepcopy(row), dependency=dependency)
        planned[key] = item
        if kind == 'unavailable':
            item['reason'] = row.get('blocking_reason') or 'No released dataset URL in the pinned registry'
        elif kind == 'extract':
            raw = next((r for r in all_rows if r['benchmark'] == 'robomimic' and
                        r['dataset'] == row['dataset'] and r.get('hdf5_type') == 'raw'), None)
            if raw is None:
                item['kind'] = 'unavailable'
                item['reason'] = 'No registered raw dataset for official extraction'
            else:
                source = add(raw, dependency=True)
                item.update(input=source['path'], depends_on=source['id'])
        if suite == 'ogbench' and kind == 'npz' and validation:
            val = dict(item, id=item['id'] + '-val', path=str(path.with_name(path.stem + '-val.npz')),
                       url=url[:-4] + '-val.npz', spec_ids=[], dependency=True)
            planned[url + '#validation'] = val
        return item

    for row in selected:
        if modality != 'all' and row.get('modality') != modality:
            continue
        if exclude_100m and row.get('shards', 1) > 1:
            continue
        add(row)
    return sorted(planned.values(), key=lambda r: (r['kind'] == 'extract', r['suite'], r['path']))
