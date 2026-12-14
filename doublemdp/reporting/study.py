#!/usr/bin/env python3
"""Export only the runs declared in a fast-comparison plan (no model imports).

The final score requires the saved evaluation protocol to be complete. An
earlier evaluation remains visible as ``latest_score`` and never becomes a
substitute for an interrupted run's final result.
"""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
import hashlib
import html
import io
import json
import math
import os
from pathlib import Path
import statistics
from zoneinfo import ZoneInfo


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError):
        return default


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def flatten(value, prefix=''):
    if isinstance(value, dict) and value:
        return {k: v for key, child in sorted(value.items())
                for k, v in flatten(child, f'{prefix}.{key}' if prefix else key).items()}
    return {prefix: value}


def cell(value):
    if value is None or isinstance(value, float) and not math.isfinite(value):
        return ''
    return canonical(value) if isinstance(value, (list, dict, bool, tuple)) else str(value)


def atomic_write(path, content):
    path = Path(path)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    temporary.write_text(content)
    temporary.replace(path)


def write_csv(path, rows, first):
    fields = list(first) + sorted(set().union(*(r.keys() for r in rows)) - set(first)) if rows else list(first)
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows({key: cell(row.get(key)) for key in fields} for row in rows)
    atomic_write(path, stream.getvalue())


def jsonl_rows(path, warnings):
    if not path.is_file():
        return []
    rows = []
    with path.open() as stream:
        for number, line in enumerate(stream, 1):
            try:
                value = json.loads(line)
                if isinstance(value, dict):
                    rows.append(value)
            except (json.JSONDecodeError, UnicodeDecodeError):
                warnings.append(f'{path}:{number}: incomplete or invalid JSON line skipped')
    return rows


def live_job(pid, job):
    """A reused/unrelated PID must not make a stale training status look live."""
    try:
        proc = Path('/proc') / str(int(pid))
        state = (proc / 'stat').read_text().rsplit(')', 1)[1].split()[0]
        command = (proc / 'cmdline').read_bytes().replace(b'\0', b' ').decode()
        return state != 'Z' and 'doublemdp.train' in command and any(
            str(job[key]) in command for key in ('config_path', 'output') if job.get(key))
    except (OSError, ValueError, TypeError):
        return False


def run_state(job, trainer, lifecycle, executed):
    saved = trainer.get('status')
    state = lifecycle.get('state', lifecycle.get('status'))
    if saved == 'complete':
        return 'complete'
    if state in ('time_limited', 'interrupted', 'failed', 'blocked', 'cancelled'):
        return state
    if saved == 'failed':
        return 'failed'
    if saved == 'paused':
        return 'paused'
    if saved == 'running' or state == 'running':
        return 'running' if live_job(lifecycle.get('pid', trainer.get('pid')), job) else 'interrupted'
    if state == 'complete':
        return 'incomplete_artifacts'  # A launcher exit alone does not certify training.
    if state in ('pending', 'unrun', 'waiting'):
        return state
    return 'interrupted' if executed else 'unrun'


def score_fields(metrics):
    raw = next((metrics[k] for k in ('return_mean', 'mean_return', 'reward_mean', 'mean_reward')
                if isinstance(metrics.get(k), (int, float))), None)
    normalized = next((metrics[k] for k in ('normalized_score_mean', 'mean_normalized_score')
                       if isinstance(metrics.get(k), (int, float))), None)
    success = metrics.get('success') if not metrics.get('success_metric_reason') else None
    if normalized is not None:
        metric, score = 'd4rl_normalized_score_x100', normalized
    elif isinstance(success, (int, float)):
        metric, score = 'success_percent', success * 100.
    else:
        metric, score = 'raw_return', raw
    if score is not None and not math.isfinite(score):
        score = None
    return dict(metric=metric, score=score, raw_return=raw, success=success,
                normalized_score=normalized, episode_mc_se=metrics.get('return_mc_se'),
                evaluation_wall_seconds=metrics.get('evaluation_wall_seconds'),
                sample_latency_seconds=metrics.get('sample_latency_seconds'))


def comparison_identity(config, data):
    """Exclude training seed/operational paths; retain all scientific settings."""
    omitted = {'seed', 'output', 'interpreter', 'execution', 'dataset_dir', 'dataset',
               'log_interval', 'save_interval', 'keep_checkpoints'}
    scientific = {key: value for key, value in config.items() if key not in omitted}
    dataset = data.get('arrays_sha256', data.get('sha256'))
    subset = data.get('dataset_subset', {})
    if config.get('dataset_subset', {}).get('percent', 100) < 100 and subset.get('source_identity'):
        # A declared per-training-seed draw is part of the replicate. Compare
        # the source and selection protocol, not that draw's realized indices
        # or fitted normalization. Fixed subset seeds remain in scientific.
        dataset = {key: subset.get(key) for key in ('source_identity', 'version', 'unit',
                   'index_space', 'total_trajectories', 'total_transitions', 'scoring', 'selection')}
    return digest({'config': scientific, 'dataset': dataset})


def collect_job(job, lifecycle, warnings):
    output = Path(job['output'])
    planned = read_json(job['config_path'], {})
    actual = read_json(output / 'config.json')
    config = actual or planned
    trainer = read_json(output / 'status.json', {})
    metrics = jsonl_rows(output / 'metrics.jsonl', warnings)
    dataset = read_json(output / 'dataset.json', {})
    identity = read_json(output / 'identity.json', {})
    runtime = read_json(output / 'runtime.json', {})
    executed = bool(trainer or metrics or (output / 'checkpoint.pkl').is_file())
    state = run_state(job, trainer, lifecycle, executed)
    updates = max([int(trainer.get('step', 0))] + [int(r.get('step', 0)) for r in metrics])
    budget = int(config.get('steps', 0))
    protocol = read_json(output / 'protocol_evaluation.json', {})
    certified = (state == 'complete' and budget > 0 and updates == budget
                 and protocol.get('complete') is True
                 and protocol.get('requested_budget') == budget
                 and protocol.get('completed_steps') == budget
                 and len(protocol.get('aggregates', [])) == 1
                 and trainer.get('code_changed_during_run') is not True
                 and trainer.get('online_interactions', 0) == 0
                 and protocol.get('training_seed', job['seed']) == job['seed'])
    records = []
    for path in sorted((output / 'evaluation_records').glob('*.json')):
        record = read_json(path)
        if record and isinstance(record.get('metrics'), dict):
            records.append({**record, 'job_id': job['id'], 'path': str(path)})
    # Finalized protocol records are also durable evidence if the journal was archived.
    if not records:
        records = [{**r, 'job_id': job['id'], 'path': str(output / 'protocol_evaluation.json')}
                   for r in protocol.get('selected_evaluations', [])]
    records.sort(key=lambda r: (r.get('step', -1), str(r.get('candidate_count'))))
    last = records[-1] if records else {}
    last_score = score_fields(last.get('metrics', {}))
    final_metrics = protocol['aggregates'][0]['metrics'] if certified else {}
    final = score_fields(final_metrics)
    if certified and final['score'] is None:
        certified = False
        final = score_fields({})
    if state == 'complete' and not certified:
        state = 'complete_evaluation_unverified'
    videos = []
    reevaluations = []
    for path in sorted((output / 'reevaluations').glob('*/record.json')):
        record = read_json(path, {})
        if isinstance(record.get('metrics'), dict):
            reevaluations.append(dict(record, job_id=job['id'], task=job['task'],
                                     method=job['method'], path=str(path)))
    reevaluated = score_fields(reevaluations[-1]['metrics']) if reevaluations else score_fields({})
    manifests = list((output / 'evaluation').glob('*.json'))
    manifests += list((output / 'reevaluations').glob('*/evaluation/*.json'))
    for path in sorted(manifests):
        metadata = read_json(path, {})
        video_name = metadata.get('video', metadata.get('path'))
        if not video_name or metadata.get('demonstration_playback') or metadata.get('demonstration'):
            continue
        video = Path(video_name)
        if not video.is_absolute():
            video = output / video
        if not video.is_file():
            continue
        expected = metadata.get('video_sha256', metadata.get('sha256'))
        valid = bool(expected and file_digest(video) == expected)
        videos.append(dict(job_id=job['id'], method=job['method'], task=job['task'], seed=job['seed'],
                           step=metadata.get('step'), path=str(video), manifest=str(path),
                           sha256=expected, hash_verified=valid, video_role=metadata.get('video_role'),
                           selected_episode=metadata.get('selected_episode'),
                           evaluation_seed=metadata.get('evaluation_seed'),
                           checkpoint_sha256=metadata.get('checkpoint_sha256')))
    row = dict(job_id=job['id'], grid=job.get('grid', {}), variant_label=(job['method'] + (' [' + ', '.join(f'{k}={v}' for k, v in job.get('grid', {}).items()) + ']' if job.get('grid') else '')), suite=job.get('suite'), method=job['method'], task=job['task'], seed=job['seed'],
               action_chunk_length=config.get('metadata', {}).get('action_chunk_length', 1),
               status=state, updates=updates, requested_updates=budget,
               progress_percent=100. * min(updates, budget) / budget if budget else None,
               final_score=final.pop('score'), final_result_validated=certified,
               metric=final['metric'] if certified else last_score['metric'] if records else None,
               latest_score=last_score['score'], latest_evaluation_step=last.get('step'),
               latest_reevaluation_score=reevaluated['score'],
               latest_reevaluation_metric=reevaluated['metric'] if reevaluations else None,
               reevaluation_count=len(reevaluations),
               evaluation_episodes=(protocol.get('selected_evaluations') or [{}])[-1].get('episodes') if certified else None,
               latest_evaluation_episodes=last.get('episodes'),
               elapsed_seconds=trainer.get('elapsed_seconds'), gpu=lifecycle.get('gpu'),
               start_time=lifecycle.get('start_time'), end_time=lifecycle.get('end_time'),
               returncode=lifecycle.get('returncode'), error=trainer.get('error') or lifecycle.get('error'),
               planned_config_hash=digest(planned), effective_config_hash=digest(config),
               planned_condition_hash=comparison_identity(planned, {}),
               effective_config_recorded=actual is not None,
               condition_hash=comparison_identity(config, dataset),
               dataset_sha256=dataset.get('arrays_sha256', identity.get('dataset_identity')),
               code_tree_hash=runtime.get('code_tree_hash'), git_head=runtime.get('git_head'),
               code_changed_during_run=trainer.get('code_changed_during_run'),
               online_interactions=trainer.get('online_interactions'),
               checkpoint_path=str(output / 'checkpoint.pkl') if (output / 'checkpoint.pkl').is_file() else None,
               config_path=job['config_path'], output=str(output), profile=config.get('profile'),
               paper_reproduction=False, verified_video_count=sum(v['hash_verified'] for v in videos))
    row.update({key: value for key, value in final.items() if key != 'metric'})
    row.update({f'accounting.{key}': value for key, value in trainer.get('accounting', {}).items()})
    params = dict(job_id=job['id'], method=job['method'], task=job['task'], seed=job['seed'],
                  config_kind='effective' if actual is not None else 'planned',
                  config_hash=digest(config), **{f'config.{key}': value for key, value in flatten(config).items()})
    provenance = read_json(job['provenance_path']) if job.get('provenance_path') else None
    archive = dict(job_id=job['id'], planned_config=planned, effective_config=actual,
                   parameter_provenance=provenance, runtime=runtime, dataset=dataset,
                   identity=identity, launcher=lifecycle, trainer=trainer, reevaluations=reevaluations)
    curves = [dict(job_id=job['id'], method=job['method'], task=job['task'], seed=job['seed'], **r) for r in metrics]
    return row, params, archive, curves, records, videos


def aggregate_rows(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row['task'], row['method'], row['planned_condition_hash'])].append(row)
    aggregates = []
    for (task, method, planned_condition), members in sorted(groups.items(), key=lambda x: str(x[0])):
        observed = defaultdict(list)
        for row in members:
            if row['final_result_validated'] and row['final_score'] is not None:
                observed[(row['condition_hash'], row['metric'])].append(row)
        if not observed:
            observed[(None, None)] = []
        for (condition, metric), complete in sorted(observed.items(), key=lambda x: str(x[0])):
            scores = [r['final_score'] for r in complete]
            aggregates.append(dict(task=task, method=method, grid=members[0].get("grid", {}), planned_condition_hash=planned_condition,
                                   condition_hash=condition, metric=metric,
                                   planned_seeds=[r['seed'] for r in members], completed_seeds=[r['seed'] for r in complete],
                                   n_complete=len(scores), n_declared=len(members),
                                   mean=statistics.mean(scores) if scores else None,
                                   std=statistics.stdev(scores) if len(scores) > 1 else None,
                                   all_seeds_complete=len(scores) == len(members),
                                   observed_condition_count=len(observed),
                                   uncertainty_note='Descriptive training-seed spread; 1–2 seeds do not establish reliable seed uncertainty.'))
    return aggregates


def display(value):
    return '—' if value is None else f'{value:.3f}' if isinstance(value, float) else str(value)


def markdown_report(summary, rows):
    counts = ', '.join(f'{key}: {value}' for key, value in sorted(summary['status_counts'].items()))
    lines = ['# Experiment progress', '', f"Updated {summary['generated_at_kst']}. {counts}.", '',
             'Final scores appear only after the declared training budget and saved evaluation protocol are complete. Latest scores from partial runs are kept separately in results.csv.', '',
             '| Task | Method | Seed | H | Status | Updates | Final score | Metric |',
             '|---|---|---:|---:|---|---:|---:|---|']
    for row in rows:
        cells = [row['task'], row.get('variant_label', row['method']), row['seed'], row['action_chunk_length'], row['status'],
                 f"{row['updates']:,}/{row['requested_updates']:,}", display(row['final_score']), row['metric'] or '—']
        lines.append('| ' + ' | '.join(str(v).replace('|', '\\|') for v in cells) + ' |')
    lines += ['', 'Success is reported in percent; raw returns are task-specific and must not be averaged across tasks. One or two training seeds give exploratory evidence, not a precise estimate of seed variability.', '',
              'Files: [results.csv](results.csv), [hyperparameters.csv](hyperparameters.csv), [configurations.jsonl](configurations.jsonl), [learning_curves.csv](learning_curves.csv), [evaluation_records.jsonl](evaluation_records.jsonl), [seed_aggregates.csv](seed_aggregates.csv), [videos.csv](videos.csv).', '']
    return '\n'.join(lines)


def render_html(summary, rows, records, videos, exports_root, curves=()):
    escape = lambda value: html.escape(str(value), quote=True)
    body = ['<!doctype html><meta charset="utf-8"><title>Experiment report</title>',
            '<style>body{font:15px system-ui;margin:2rem;color:#17212b}table{border-collapse:collapse}td,th{padding:.4rem;border:1px solid #ccd3da;text-align:left}svg{max-width:100%;background:#fafbfc}small{color:#52606d}</style>',
            '<h1>Experiment report</h1>', f"<p>Updated {escape(summary['generated_at_kst'])}. {escape(summary['status_counts'])}</p>",
            '<p>Final scores require completed training and evaluation. Consult the saved profile and provenance before making reproduction claims.</p>',
            '<p><a href="results.csv">Results CSV</a> · <a href="hyperparameters.csv">Hyperparameters CSV</a> · <a href="progress.md">Progress table</a> · <a href="configurations.jsonl">Exact configurations</a></p>',
            '<table><tr><th>Task</th><th>Method</th><th>Seed</th><th>H</th><th>Status</th><th>Updates</th><th>Final score</th><th>Metric</th></tr>']
    for row in rows:
        values = [row['task'], row.get('variant_label', row['method']), row['seed'], row['action_chunk_length'], row['status'],
                  f"{row['updates']:,}/{row['requested_updates']:,}", display(row['final_score']), row['metric'] or '—']
        body.append('<tr>' + ''.join(f'<td>{escape(value)}</td>' for value in values) + '</tr>')
    body.append('</table>')
    manual = defaultdict(list)
    for row in rows:
        if row.get('latest_reevaluation_score') is not None:
            manual[(row['task'], row['latest_reevaluation_metric'])].append(row)
    if manual:
        body.append('<h2>Latest separate checkpoint reevaluations</h2>'
                    '<p>These measurements do not replace the original final-budget protocol scores. '
                    '<a href="reevaluations.csv">All reevaluation seeds, settings, and metrics</a>.</p>')
        for (task, metric), members in sorted(manual.items()):
            values = [row['latest_reevaluation_score'] for row in members]
            low, high = min([0.] + values), max([1.] + values)
            span = high-low or 1
            height = 45 + 30 * len(members)
            body.append(f'<h3>{escape(task)} · {escape(metric)}</h3>'
                        f'<svg viewBox="0 0 900 {height}" role="img" aria-label="Separate checkpoint reevaluation scores">')
            for index, row in enumerate(members):
                value = row['latest_reevaluation_score']
                x, y = 350 + (value-low)/span*400, 25 + index*30
                label = f'{row.get("variant_label", row["method"])} · seed {row["seed"]}'
                body.append(f'<text x="5" y="{y+5}">{escape(label)}</text>'
                            f'<path d="M350 {y}H750" stroke="#e1e6eb"/>'
                            f'<circle cx="{x:.2f}" cy="{y}" r="5" fill="#007f79"/>'
                            f'<text x="770" y="{y+5}">{value:.3f}</text>')
            body.append('</svg>')
    body.append('<h2>Final scores by task and baseline</h2>'
                '<p>Each point is one completed training seed. Missing results are labeled pending; scores are never averaged across tasks.</p>')
    task_rows = defaultdict(list)
    for row in rows: task_rows[row['task']].append(row)
    for task, members in sorted(task_rows.items()):
        methods = sorted({row.get('variant_label', row['method']) for row in members})
        scored = [row for row in members if row['final_result_validated']]
        metrics = sorted({row['metric'] for row in scored}) or ['pending']
        for metric in metrics:
            measured = [row for row in scored if row['metric'] == metric]
            values = [row['final_score'] for row in measured]
            low, high = min([0.] + values), max([1.] + values)
            span = high-low or 1
            low, high = low-.05*span, high+.05*span
            x = lambda value: 175+(value-low)/(high-low)*500
            height = 65+32*len(methods)
            body.append(f'<h3>{escape(task)} · {escape(metric)}</h3>'
                        f'<svg viewBox="0 0 820 {height}" role="img" aria-label="Final scores per baseline and seed">')
            for index, method in enumerate(methods):
                y = 28+index*32
                completed = [row for row in measured if row.get('variant_label', row['method']) == method]
                declared = [row for row in members if row.get('variant_label', row['method']) == method]
                body.append(f'<text x="5" y="{y+5}">{escape(method)}</text>'
                            f'<path d="M175 {y}H675" stroke="#e1e6eb"/>'
                            f'<text x="690" y="{y+5}">{len(completed)}/{len(declared)} seeds</text>')
                for row in completed:
                    fill = '#1966a4' if row['seed'] % 2 == 0 else '#d46922'
                    offset = -4 if row['seed'] % 2 == 0 else 4
                    body.append(f'<circle cx="{x(row["final_score"]):.2f}" cy="{y+offset}" r="5" fill="{fill}">'
                                f'<title>{escape(method)} seed {row["seed"]}: {row["final_score"]:.3f}</title></circle>')
                if not completed: body.append(f'<text x="185" y="{y+5}" fill="#777">pending</text>')
            body.append(f'<text x="175" y="{height-8}">{low:.2f}</text><text x="625" y="{height-8}">{high:.2f}</text></svg>')
    by_id = {row['job_id']: row for row in rows}
    grouped = defaultdict(lambda: defaultdict(list))
    for record in records:
        row = by_id[record['job_id']]
        score = score_fields(record.get('metrics', {}))
        if score['score'] is not None:
            grouped[(row['task'], score['metric'])][(row.get('variant_label', row['method']), row['seed'])].append((record['step'], score['score']))
    for point in curves:
        if point.get('phase') != 'diagnostic':
            continue
        row = by_id[point['job_id']]
        for metric in ('diagnostics/squared_bellman_error', 'diagnostics/q_mean'):
            value = point.get(metric)
            if isinstance(value, (int, float)) and math.isfinite(value):
                grouped[(row['task'], metric)][(row.get('variant_label', row['method']), row['seed'])].append((point['step'], value))
    colors = ['#1b6ca8','#c34b1d','#548530','#8046a0','#bd3786','#007f79','#9b7315','#546986','#e26a6a','#633d28','#683ed4','#367414','#aa2450']
    for (task, metric), curves in sorted(grouped.items()):
        points = [p for values in curves.values() for p in values]
        xmax = max(p[0] for p in points) or 1
        ymin, ymax = min(p[1] for p in points), max(p[1] for p in points)
        margin = max((ymax-ymin)*.1, abs(ymax)*.01, 1e-9) if metric.startswith('diagnostics/') else max((ymax-ymin)*.1, 1.)
        ymin, ymax = ymin-margin, ymax+margin
        x = lambda value: 65+value/xmax*660
        y = lambda value: 260-(value-ymin)/(ymax-ymin)*220
        explanation = ('fixed offline batch, current online ensemble mean; sampled next actions with an independent fixed seed'
                       if metric.startswith('diagnostics/') else 'fixed scheduled evaluations')
        body.append(f'<h2>{escape(task)}</h2><p>{escape(metric)}; {explanation}. Lines join measured points only.</p>')
        body.append(f'<svg viewBox="0 0 780 310" role="img" aria-label="{escape(metric)} by training update"><path d="M65 40V260H725" stroke="#778899" fill="none"/>')
        body.append(f'<text x="65" y="285">0</text><text x="680" y="285">{xmax:,}</text><text x="310" y="305">Training updates</text><text x="3" y="48">{ymax:.3g}</text><text x="3" y="260">{ymin:.3g}</text>')
        legend = []
        for index, ((method, seed), values) in enumerate(sorted(curves.items())):
            color = colors[index % len(colors)]
            coordinates = ' '.join(f'{x(a):.2f},{y(b):.2f}' for a, b in sorted(values))
            body.append(f'<polyline points="{coordinates}" fill="none" stroke="{color}" stroke-width="2"/>')
            for step, value in values:
                body.append(f'<circle cx="{x(step):.2f}" cy="{y(value):.2f}" r="4" fill="{color}"><title>{escape(method)} seed {seed}: update {step}, {value:.3f}</title></circle>')
            legend.append(f'<span style="color:{color}">{escape(method)} seed {seed}</span>')
        body.append('</svg><p>' + ' · '.join(legend) + '</p>')
    body.append('<h2>Policy gallery: every selected experiment</h2>'
                '<p>First fixed held-out episode, not the highest-scoring rollout. Missing videos remain visible.</p>'
                '<style>.gallery{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:1rem}'
                '.experiment{border:1px solid #ccd3da;padding:1rem;border-radius:8px}.experiment video{width:100%}'
                '.experiment[hidden]{display:none}label{margin-right:1rem}</style>')
    for field, title in [('task', 'Task'), ('method', 'Baseline')]:
        body.append(f'<label>{title} <select id="filter-{field}"><option value="">All</option>')
        for value in sorted({row[field] for row in rows}):
            body.append(f'<option value="{escape(value)}">{escape(value)}</option>')
        body.append('</select></label>')
    by_video = defaultdict(list)
    for video in videos:
        if video['hash_verified']: by_video[video['job_id']].append(video)
    body.append('<div class="gallery">')
    for row in sorted(rows, key=lambda r: (r['task'], r['method'], r['seed'])):
        body.append(f'<article class="experiment" data-task="{escape(row["task"])}" data-method="{escape(row["method"])}">'
                    f'<h3>{escape(row.get("variant_label", row["method"]))} · seed {row["seed"]} · H={row["action_chunk_length"]}</h3><p>{escape(row["task"])}</p>'
                    f'<p>{escape(row["status"])} · score {display(row["final_score"])} {escape(row["metric"] or "")}</p>')
        clips = sorted(by_video[row['job_id']], key=lambda v: (v.get('selected_episode') or 0, v.get('step') or 0))
        if clips:
            for clip in clips:
                url = escape(os.path.relpath(clip['path'], exports_root))
                body.append(f'<video controls preload="none" src="{url}"></video>'
                            f'<p>Episode {escape(clip.get("selected_episode"))}, update {escape(clip.get("step"))} · '
                            f'<a href="{url}">Download video</a></p>')
        else:
            body.append('<p>Video not available yet.</p>')
        heatmaps = Path(row['output']) / 'visualization' / 'pointmaze' / 'index.html' if row.get('output') else None
        if row['method'] in ('fin', 'qflow', 'rql') and heatmaps is not None and heatmaps.is_file():
            url = escape(os.path.relpath(heatmaps, exports_root))
            body.append(f'<p><a href="{url}">Pointmaze inner-value heatmaps by checkpoint (k=0, 0.5, 1)</a></p>')
        actor_gallery = heatmaps.parent / 'actor_update' / 'index.html' if heatmaps is not None else None
        if actor_gallery is not None and actor_gallery.is_file():
            url = escape(os.path.relpath(actor_gallery, exports_root))
            body.append(f'<p><a href="{url}">PointMaze actor-update values and gradients by checkpoint</a></p>')
        body.append('</article>')
    body.append('</div><script>function filterExperiments(){const t=document.getElementById("filter-task").value;'
                'const m=document.getElementById("filter-method").value;'
                'document.querySelectorAll(".experiment").forEach(e=>e.hidden=!!((t&&e.dataset.task!==t)||(m&&e.dataset.method!==m)));}'
                'document.querySelectorAll("select[id^=filter-]").forEach(e=>e.addEventListener("change",filterExperiments));</script>')
    return '\n'.join(body) + '\n'


def summarize(plan_path):
    plan_path = Path(plan_path).resolve()
    plan = read_json(plan_path)
    if not plan or not isinstance(plan.get('jobs'), list):
        raise ValueError('Plan must contain a jobs list')
    jobs = plan['jobs']
    if len({job['id'] for job in jobs}) != len(jobs):
        raise ValueError('Duplicate job IDs in plan')
    output = plan_path.parent / 'exports'
    if output.is_symlink():
        raise ValueError('Refusing to publish through an exports symlink')
    output.mkdir(parents=True, exist_ok=True)
    lifecycle = read_json(plan_path.parent / 'launcher_status.json', {}).get('jobs', {})
    rows, parameters, archives, curves, records, videos, warnings = [], [], [], [], [], [], []
    for job in jobs:
        values = collect_job(job, lifecycle.get(job['id'], {}), warnings)
        for destination, value in zip((rows, parameters, archives), values[:3]):
            destination.append(value)
        for destination, value in zip((curves, records, videos), values[3:]):
            destination.extend(value)
    summary = dict(schema_version=1, generated_at_kst=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds'),
                   plan=str(plan_path), plan_sha256=file_digest(plan_path), protocol=plan.get('protocol'),
                   source_root=plan.get('source_root'), declared_jobs=len(jobs),
                   status_counts=dict(Counter(row['status'] for row in rows)),
                   validated_final_results=sum(row['final_result_validated'] for row in rows),
                   all_declared_jobs_complete=bool(rows) and all(row['final_result_validated'] for row in rows),
                   paper_reproduction=False, warnings=warnings)
    write_csv(output / 'results.csv', rows, ['job_id','suite','task','method','seed','action_chunk_length','status','updates','requested_updates','final_score','metric'])
    write_csv(output / 'hyperparameters.csv', parameters, ['job_id','task','method','seed','config_kind','config_hash'])
    write_csv(output / 'learning_curves.csv', curves, ['job_id','task','method','seed','step','phase','time'])
    write_csv(output / 'seed_aggregates.csv', aggregate_rows(rows), ['task','method','metric','n_complete','n_declared','mean','std'])
    write_csv(output / 'videos.csv', videos, ['job_id','task','method','seed','step','path','hash_verified'])
    write_csv(output / 'reevaluations.csv', [r for archive in archives for r in archive['reevaluations']],
              ['job_id', 'task', 'method', 'training_seed', 'evaluation_seed', 'step', 'requested_episodes', 'metrics'])
    atomic_write(output / 'configurations.jsonl', ''.join(canonical(row)+'\n' for row in archives))
    atomic_write(output / 'evaluation_records.jsonl', ''.join(canonical(row)+'\n' for row in records))
    atomic_write(output / 'progress.md', markdown_report(summary, rows))
    atomic_write(output / 'index.html', render_html(summary, rows, records, videos, output, curves))
    atomic_write(output / 'summary.json', json.dumps(summary, indent=2, allow_nan=False)+'\n')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.plan)
    print(json.dumps({key: result[key] for key in ('declared_jobs','status_counts','validated_final_results','all_declared_jobs_complete')}, indent=2))
    print(args.plan.resolve().parent / 'exports' / 'index.html')


if __name__ == '__main__':
    main()
