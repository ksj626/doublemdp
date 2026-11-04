#!/usr/bin/env python3
"""Run a prepared controlled comparison on one worker per GPU, with a wall deadline.

Never starts the old reproduction queues. Re-running the same command resumes
checkpoints and skips completed jobs; --retry-failed is explicit.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tarfile
import time

from doublemdp.registry import ROOT


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return {} if default is None else default


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def process_identity(pid):
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        if fields[0] == 'Z':
            return None
        return {'pid': int(pid), 'ppid': int(fields[1]), 'start_ticks': fields[19]}
    except (FileNotFoundError, ProcessLookupError):
        return None


def is_same_process(record):
    current = process_identity(record.get('pid', -1))
    return current is not None and current['start_ticks'] == record.get('start_ticks')


def descendants(pid):
    """Include isolated simulator children even when they create new sessions."""
    processes = []
    for entry in Path('/proc').iterdir():
        if entry.name.isdigit():
            info = process_identity(int(entry.name))
            if info:
                processes.append(info)
    found = {pid}
    while True:
        added = {row['pid'] for row in processes if row['ppid'] in found}
        if added <= found:
            break
        found.update(added)
    return [row for row in processes if row['pid'] in found]


def signal_record(record, sig):
    if is_same_process(record):
        try:
            os.kill(record['pid'], sig)
            return True
        except ProcessLookupError:
            pass
    return False


def freeze_source(study, source_root):
    """Copy the verified source archive, allowing safe resume after IDE edits."""
    from doublemdp.experiments.code_identity import current_identity, snapshot_code
    destination = study / 'source'
    record_path = study / 'source_snapshot' / 'code_identity.start.json'
    if destination.exists():
        record = read_json(record_path)
        if not record or current_identity(destination)['tree_hash'] != record['tree_hash']:
            raise ValueError('Frozen source is missing or changed; preserve this study and repair from its source archive')
        return destination
    snapshot = snapshot_code(study / 'source_snapshot', root=source_root)
    temporary = study / 'source.preparing'
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir()
    with tarfile.open(snapshot['archive_path'], 'r:gz') as archive:
        for member in archive.getmembers():
            relative = Path(member.name)
            if not member.isfile() or relative.is_absolute() or '..' in relative.parts:
                raise ValueError('Invalid member in source snapshot')
            target = temporary / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.extractfile(member).read())
            target.chmod(member.mode)
    if current_identity(temporary)['tree_hash'] != snapshot['tree_hash']:
        raise ValueError('Extracted source does not match its verified archive')
    temporary.rename(destination)
    return destination


def validate_plan(plan, study):
    from doublemdp.experiments.configuration import config_hash
    jobs = plan['jobs']
    if not jobs or len({job['id'] for job in jobs}) != len(jobs):
        raise ValueError('Plan needs nonempty unique job IDs')
    outputs = []
    datasets = {}
    for job in jobs:
        config_path = Path(job['config_path'])
        config = read_json(config_path)
        output = Path(job['output']).resolve()
        if not output.is_relative_to(study) or output == study:
            raise ValueError(f'Output must belong to this study: {output}')
        if Path(config['output']).resolve() != output:
            raise ValueError(f'Plan/config output mismatch: {job["id"]}')
        if config['method'] != job['method'] or config['seed'] != job['seed']:
            raise ValueError(f'Plan/config identity mismatch: {job["id"]}')
        if job.get('config_hash') and config_hash(config) != job['config_hash']:
            raise ValueError(f'Prepared configuration hash mismatch: {job["id"]}')
        data = config.get('data', {})
        task_id = data.get('canonical_task_id') or data.get('id')
        if task_id and task_id != job['task']:
            raise ValueError(f'Plan/config task mismatch: {job["id"]}')
        if job.get('dataset_sha256'):
            dataset = Path(job['dataset']).resolve()
            if Path(config['dataset']).resolve() != dataset:
                raise ValueError(f'Plan/config dataset mismatch: {job["id"]}')
            if dataset not in datasets:
                datasets[dataset] = digest(dataset)
            if datasets[dataset] != job['dataset_sha256']:
                raise ValueError(f'Prepared dataset hash mismatch: {dataset}')
        if not Path(job['interpreter']).is_file():
            raise FileNotFoundError(job['interpreter'])
        outputs.append(output)
    if len(set(outputs)) != len(outputs):
        raise ValueError('Jobs must have distinct outputs')


def completed(job):
    from doublemdp.reporting.study import score_fields
    from doublemdp.experiments.configuration import config_hash
    output = Path(job['output'])
    status = read_json(output / 'status.json')
    evaluation = read_json(output / 'protocol_evaluation.json')
    expected = int(read_json(job['config_path']).get('steps', 0))
    actual = read_json(output / 'config.json')
    recorded_hash = status.get('identity', {}).get('config_hash')
    if recorded_hash and config_hash(actual) != recorded_hash:
        return False
    aggregates = evaluation.get('aggregates', [])
    return (status.get('status') == 'complete' and expected > 0
            and status.get('step') == expected and evaluation.get('complete') is True
            and evaluation.get('requested_budget') == expected
            and evaluation.get('completed_steps') == expected
            and evaluation.get('training_seed') == job['seed']
            and status.get('online_interactions', 0) == 0
            and status.get('code_changed_during_run') is not True
            and len(aggregates) == 1
            and score_fields(aggregates[0].get('metrics', {}))['score'] is not None)


def run_command(job, source, gpu):
    output = Path(job['output'])
    checkpoint = output / 'checkpoint.pkl'
    # Resume the effective config, including frozen preprocessing, when present.
    config = output / 'config.json' if checkpoint.exists() else Path(job['config_path'])
    command = [job['interpreter'], '-u', '-m', 'doublemdp.train', '--config', str(config)]
    if checkpoint.exists():
        command += ['--resume', str(checkpoint)]
    from doublemdp.runtime.environments import worker_environment
    execution = read_json(config).get('execution', {})
    env = worker_environment(job['interpreter'], gpu, source,
        render=execution.get('render', 'osmesa'), runtimes=execution.get('runtimes'))
    return command, env


def report(plan_path, source, study, timeout=30):
    with (study / 'report.log').open('a') as log:
        try:
            result = subprocess.run([sys.executable, str(source / 'scripts/summarize_fast_comparison.py'),
                                     '--plan', str(plan_path)], cwd=source, stdout=log,
                                    stderr=subprocess.STDOUT, timeout=timeout)
        except subprocess.TimeoutExpired:
            return 124
    return result.returncode


def main(argv=None):
    invocation_started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--gpus', default='0,1,2,3,4,5,6,7')
    parser.add_argument('--hours', type=float, default=12)
    parser.add_argument('--grace-seconds', type=float, default=120,
                        help='Checkpoint grace within, not added to, the wall-time budget')
    parser.add_argument('--suite', default='all', help='Optional benchmark filter (toy, ogbench, d4rl, robomimic, ...)')
    parser.add_argument('--methods', help='Optional comma-separated subset of the prepared methods')
    parser.add_argument('--retry-failed', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--stop', action='store_true', help='Request a checkpoint stop of this study only')
    args = parser.parse_args(argv)
    plan_path = args.plan.resolve()
    study = plan_path.parent
    plan = read_json(plan_path)
    if args.stop:
        write_json(study / 'stop_requested.json', {'requested_at_utc': utc()})
        print(f'Stop requested: {study}')
        return 0
    gpus = args.gpus.split(',')
    if not gpus or (gpus != ['cpu'] and any(not gpu.isdigit() for gpu in gpus)) or len(set(gpus)) != len(gpus):
        parser.error('--gpus must be cpu or distinct comma-separated GPU indices')
    if (not math.isfinite(args.hours) or not math.isfinite(args.grace_seconds)
            or args.hours <= 0 or args.grace_seconds < 0 or args.hours * 3600 <= args.grace_seconds):
        parser.error('--hours must be positive and exceed the checkpoint grace period')
    methods = set(args.methods.split(',')) if args.methods else {job['method'] for job in plan['jobs']}
    unknown = methods - {job['method'] for job in plan['jobs']}
    if unknown:
        parser.error(f'Unknown methods: {sorted(unknown)}')
    selected = [job for job in plan['jobs'] if job['method'] in methods
                and (args.suite == 'all' or job['suite'] == args.suite)]
    if not selected:
        parser.error('No jobs selected')
    if args.dry_run:
        validate_plan(plan, study)
        print(json.dumps({'jobs': len(selected), 'gpus': gpus, 'hours': args.hours,
                          'suite': args.suite, 'methods': sorted(methods),
                          'already_complete': sum(completed(job) for job in selected)}, indent=2))
        return 0
    lock = (study / 'launcher.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('A launcher already owns this study')
    # Clear an old stop before preparation; a new request during preparation is retained.
    (study / 'stop_requested.json').unlink(missing_ok=True)
    validate_plan(plan, study)
    state_path = study / 'launcher_status.json'
    previous = read_json(state_path)
    fingerprints = {job['id']: digest(job['config_path']) for job in plan['jobs']}
    if previous and (previous.get('plan_sha256') != digest(plan_path)
                     or previous.get('config_sha256') != fingerprints):
        raise ValueError('Plan/config changed after launch; use a new study directory')
    for row in previous.get('jobs', {}).values():
        if any(is_same_process(record) for record in row.get('owned_processes', [])):
            raise RuntimeError('A previous worker is still alive; do not start a duplicate study launcher')
    if gpus != ['cpu']:
        observed_gpus = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index', '--format=csv,noheader'], text=True, timeout=15).split()
        if not set(gpus) <= set(observed_gpus):
            raise ValueError(f'Requested GPUs not found; available={observed_gpus}')
    source = freeze_source(study, Path(plan.get('source_root', ROOT)))
    runtime_directory = study / 'runtime'
    runtime_directory.mkdir(exist_ok=True)
    for index, interpreter in enumerate(sorted({job['interpreter'] for job in plan['jobs']})):
        record_path = runtime_directory / f'environment_{index}.json'
        packages = subprocess.check_output([interpreter, '-m', 'pip', 'freeze'], text=True, timeout=60)
        record = {'interpreter': interpreter, 'pip_freeze': packages}
        if record_path.exists() and read_json(record_path) != record:
            raise ValueError(f'Runtime packages changed since this study started: {interpreter}')
        write_json(record_path, record)
    rows = previous.get('jobs', {})
    for job in plan['jobs']:
        row = rows.setdefault(job['id'], {'state': 'pending', 'attempts': []})
        if completed(job):
            row['state'] = 'complete'
        elif row['state'] == 'complete':
            row['state'] = 'failed'
            row['error'] = 'Previously completed run is missing validated completion artifacts; inspect before --retry-failed'
        elif row['state'] == 'running':
            row['state'] = 'interrupted'
    pending = [job for job in selected if rows[job['id']]['state'] != 'complete'
               and (args.retry_failed or rows[job['id']]['state'] != 'failed')]
    # Longest families first avoids leaving all diffusion evaluation at the end.
    cost = {'idql': 10, 'qsm_offline_port': 8, 'bdpo': 7, 'diffusion_ql': 6,
            'rql': 5, 'adjointer': 5, 'qam': 4, 'qflow': 3, 'dac': 3}
    pending.sort(key=lambda job: -cost.get(job['method'], 1))
    start = invocation_started
    deadline = start + args.hours * 3600
    stopping = None
    stop_at = None
    running = {}
    state = {'schema_version': 1, 'plan_sha256': digest(plan_path), 'config_sha256': fingerprints,
             'controller': process_identity(os.getpid()), 'started_at_utc': utc(), 'hours': args.hours,
             'gpus': gpus, 'frozen_source': str(source), 'state': 'running', 'jobs': rows}

    def save():
        state['updated_at_utc'] = utc()
        state['wall_seconds'] = time.monotonic() - start
        write_json(state_path, state)

    def request_stop(signum, frame):
        nonlocal stopping
        stopping = stopping or 'interrupted'

    handlers = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    save()
    print(f'{len(pending)} remaining jobs, {len(gpus)} GPUs, {args.hours:g}-hour limit. Outputs: {study}', flush=True)
    last_report = start
    try:
        while pending or running:
            now = time.monotonic()
            if now >= deadline - args.grace_seconds:
                stopping = stopping or 'time_limited'
            if (study / 'stop_requested.json').exists():
                stopping = stopping or 'interrupted'
            if stopping and stop_at is None:
                stop_at = now
                state['state'] = 'stopping'
                state['stop_reason'] = stopping
                for item in running.values():
                    owned = descendants(item['process'].pid)
                    rows[item['job']['id']]['owned_processes'] = owned
                    signal_record(item['identity'], signal.SIGTERM)
                print(f'{stopping}: saving checkpoints (up to {args.grace_seconds:g}s).', flush=True)
            for gpu, item in list(running.items()):
                job = item['job']
                row = rows[job['id']]
                process = item['process']
                if process.poll() is None:
                    current = descendants(process.pid)
                    owned = { (r['pid'], r['start_ticks']): r for r in row.get('owned_processes', []) + current }
                    row['owned_processes'] = list(owned.values())
                    if stopping and now >= min(deadline, stop_at + args.grace_seconds):
                        for record in reversed(row['owned_processes']):
                            signal_record(record, signal.SIGKILL)
                        row['forced_stop'] = True
                    continue
                # Clean only this launch's surviving isolated simulator processes.
                for record in row.get('owned_processes', []):
                    signal_record(record, signal.SIGKILL)
                row['returncode'] = process.returncode
                row['end_time'] = utc()
                row['state'] = 'complete' if completed(job) else stopping or 'failed'
                row['attempts'][-1].update(returncode=process.returncode, end_time=row['end_time'], state=row['state'])
                item['log'].close()
                del running[gpu]
                print(f'{row["state"]}: {job["id"]}', flush=True)
            if not stopping:
                for gpu in gpus:
                    if gpu in running or not pending:
                        continue
                    job = pending.pop(0)
                    row = rows[job['id']]
                    output = Path(job['output'])
                    output.mkdir(parents=True, exist_ok=True)
                    attempts = row.setdefault('attempts', [])
                    command, env = run_command(job, source, gpu)
                    attempt = {'start_time': utc(), 'gpu': gpu, 'argv': command, 'cwd': str(source),
                               'environment': {key: env[key] for key in ('CUDA_VISIBLE_DEVICES', 'JAX_PLATFORMS',
                                  'XLA_PYTHON_CLIENT_PREALLOCATE', 'OMP_NUM_THREADS', 'PYTHONPATH',
                                  'MUJOCO_GL', 'PYOPENGL_PLATFORM', 'LD_LIBRARY_PATH')}}
                    write_json(output / f'command_attempt_{len(attempts) + 1}.json', attempt)
                    log = (output / f'launch_attempt_{len(attempts) + 1}.log').open('a')
                    process = subprocess.Popen(command, cwd=source, env=env, stdout=log,
                                               stderr=subprocess.STDOUT, start_new_session=True)
                    identity = process_identity(process.pid)
                    attempts.append(attempt)
                    row.update(state='running', pid=process.pid, gpu=gpu, start_time=attempt['start_time'],
                               owned_processes=[identity] if identity else [])
                    running[gpu] = dict(job=job, process=process, identity=identity or {}, log=log)
                    print(f'GPU {gpu}: {job["id"]}', flush=True)
            save()
            if not stopping and now - last_report >= 60:
                report_budget = min(5, deadline - args.grace_seconds - time.monotonic())
                if report_budget > 0:
                    state['report_returncode'] = report(plan_path, source, study, report_budget)
                last_report = time.monotonic()
                print(dict(Counter(row['state'] for row in rows.values())), flush=True)
            if stopping and not running:
                break
            if running:
                time.sleep(2)
    finally:
        # Also protects against Python exceptions; never leave an owned GPU job behind.
        for item in running.values():
            stored = rows[item['job']['id']].get('owned_processes', [])
            owned = {(record['pid'], record['start_ticks']): record
                     for record in stored + descendants(item['process'].pid)}
            for record in reversed(list(owned.values())):
                signal_record(record, signal.SIGKILL)
            item['process'].wait()
            item['log'].close()
            rows[item['job']['id']]['state'] = stopping or 'interrupted'
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
        state['state'] = stopping or ('complete' if all(rows[job['id']]['state'] == 'complete' for job in selected) else 'finished_with_failures')
        state['ended_at_utc'] = utc()
        save()
        state['report_returncode'] = report(plan_path, source, study)
        save()
        print(json.dumps({'state': state['state'], 'counts': dict(Counter(row['state'] for row in rows.values())),
                          'progress': str(study / 'exports/progress.md')}, indent=2), flush=True)
    return 0 if state['state'] == 'complete' else 2


if __name__ == '__main__':
    raise SystemExit(main())
