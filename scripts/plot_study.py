"""PNG plots for a sweep study: learning curves, final evaluation, training diagnostics.

    python scripts/plot_study.py ~/doublemdp_outputs/my_study [--out DIR] [--smooth 10]

Reads plan.json and each run's metrics.jsonl / protocol_evaluation.json directly
(no model imports). Seeds of one (task, method, grid variant) are aggregated as
mean +- standard error. Variants are named `method` when the study compares single
settings, or `method-key=value,...` with the grid keys that vary across the study.
"""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
import numpy as np

from doublemdp.reporting.study import score_fields

# Fixed categorical order (validated palette); never cycled past eight.
PALETTE = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#4a3aa7', '#e34948']
METRIC_LABEL = dict(success_percent='Success (%)', d4rl_normalized_score_x100='Normalized score',
                    raw_return='Return')
# Fixed-batch probes stay separate from training-batch values and losses.
DIAGNOSTICS = [('Squared Bellman error (fixed batch)', ('diagnostics/squared_bellman_error',), True),
               ('Q estimate (fixed batch)', ('diagnostics/q_mean',), False),
               ('Q estimate (training batch)', ('q_mean', 'critic/q_mean'), False),
               ('Critic loss', ('critic_loss', 'critic/critic_loss'), True),
               ('Actor loss', ('actor_loss', 'actor/actor_loss'), False),
               ('BC / flow loss', ('bc_loss', 'actor/bc_flow_loss'), True),
               ('Gradient norm', ('grad/norm',), True)]


def task_name(task):
    name = task.split(':', 1)[-1]
    return re.sub(r'-v\d+$', '', name.replace('-singletask', '').replace('-navigate', ''))


def read_jsonl(path):
    try:
        with open(path) as handle:
            return [json.loads(line) for line in handle if line.strip()]
    except FileNotFoundError:
        return []


def load_runs(study):
    jobs = json.loads((study / 'plan.json').read_text())['jobs']
    grids = [job.get('grid') or {} for job in jobs]
    varying = [k for k in dict.fromkeys(k for g in grids for k in g)
               if len({json.dumps(g.get(k)) for g in grids}) > 1]
    short = {k: k.rsplit('.', 1)[-1] for k in varying}
    if len(set(short.values())) < len(short):
        short = {k: k for k in varying}
    runs = []
    for job, grid in zip(jobs, grids):
        config = ','.join(f'{short[k]}={grid[k]}' for k in varying if k in grid)
        out = Path(job['output'])
        if not out.exists() and 'runs' in out.parts:  # Study moved after planning.
            out = study.joinpath(*out.parts[out.parts.index('runs'):])
        records = read_jsonl(out / 'metrics.jsonl')
        evals = [(r['step'], score_fields(r)) for r in records if r.get('phase') == 'evaluation']
        evals = [(step, s) for step, s in evals if s['score'] is not None]
        protocol = out / 'protocol_evaluation.json'
        protocol = json.loads(protocol.read_text()) if protocol.exists() else {}
        final, complete = None, bool(protocol.get('complete') and protocol.get('aggregates'))
        if complete:
            final = score_fields(protocol['aggregates'][0]['metrics'])
        elif evals:
            final = evals[-1][1]  # Latest scheduled evaluation of an unfinished run.
        runs.append(dict(task=job['task'], method=job['method'], seed=job['seed'],
                         label=job['method'] + (f'-{config}' if config else ''),
                         evals=evals, diagnostics=[r for r in records if r.get('phase') in ('train', 'diagnostic')],
                         final=final if final and final['score'] is not None else None,
                         complete=complete))
    return runs


def colors_for(runs):
    labels = list(dict.fromkeys(r['label'] for r in runs))
    if len(labels) <= len(PALETTE):
        return {label: PALETTE[i] for i, label in enumerate(labels)}
    # Too many variants for distinct hues: one hue per method, shaded light -> dark by variant.
    by_method = defaultdict(list)
    for r in runs:
        if r['label'] not in by_method[r['method']]:
            by_method[r['method']].append(r['label'])
    if len(by_method) > len(PALETTE):  # More agents than validated hues: 20-colour fallback.
        return {label: plt.get_cmap('tab20')(i % 20) for i, label in enumerate(labels)}
    colors = {}
    for i, (method, members) in enumerate(by_method.items()):
        base = np.array(to_rgb(PALETTE[i % len(PALETTE)]))
        for j, label in enumerate(members):
            shade = 0.9 * (j + 1) / (len(members) + 1) - 0.45  # -0.45 lighter ... +0.45 darker
            colors[label] = tuple(base + (1 - base) * (-shade) if shade < 0 else base * (1 - 0.7 * shade))
    return colors


def mean_se(series):
    """series: list of {step: value} per seed -> steps, mean, standard error."""
    steps = sorted({s for seed in series for s in seed})
    values = [[seed[s] for seed in series if s in seed] for s in steps]
    mean = np.array([np.mean(v) for v in values])
    se = np.array([np.std(v, ddof=1) / math.sqrt(len(v)) if len(v) > 1 else 0. for v in values])
    return np.array(steps), mean, se


def smooth(values, window):
    if window <= 1 or len(values) < window:
        return values
    kernel = np.ones(window) / window
    padded = np.concatenate([np.full(window - 1, values[0]), values])
    return np.convolve(padded, kernel, mode='valid')


def style(ax, title=None, xlabel=None, ylabel=None):
    ax.grid(True, color='#e6e6e3', linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color('#9a9a96')
    ax.tick_params(colors='#52514e', labelsize=8)
    if title: ax.set_title(title, fontsize=10, color='#0b0b0b')
    if xlabel: ax.set_xlabel(xlabel, fontsize=9, color='#52514e')
    if ylabel: ax.set_ylabel(ylabel, fontsize=9, color='#52514e')


def step_axis(ax):
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda x, _: f'{x/1e6:g}M' if x >= 1e6 else f'{x/1e3:g}k' if x else '0'))


def grid_axes(n, ncols, width=3.6, height=2.8):
    ncols = min(ncols, n)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(width * ncols, height * nrows + 0.8), squeeze=False)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    return fig, axes.flat


def legend(fig, colors, extra=()):
    handles = [Line2D([], [], color=c, linewidth=2, label=l) for l, c in colors.items()] + list(extra)
    fig.legend(handles=handles, loc='lower center', ncol=min(len(handles), 5), frameon=False, fontsize=8)


def save(fig, path, legend_rows):
    fig.tight_layout(rect=(0, 0.035 + 0.03 * legend_rows, 1, 0.97))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor='white')
    plt.close(fig)
    print(path)


def plot_curve(ax, members, colors):
    metric = None
    for label, seeds in members.items():
        series = [{step: s['score'] for step, s in r['evals']} for r in seeds if r['evals']]
        if not series:
            continue
        metric = metric or next(r['evals'][0][1]['metric'] for r in seeds if r['evals'])
        steps, mean, se = mean_se(series)
        ax.plot(steps, mean, color=colors[label], linewidth=1.6, marker='o', markersize=3)
        ax.fill_between(steps, mean - se, mean + se, color=colors[label], alpha=0.15, linewidth=0)
    step_axis(ax)
    return metric


def plot_learning_curves(runs, colors, out, ncols):
    tasks = defaultdict(lambda: defaultdict(list))
    for r in runs:
        tasks[r['task']][r['label']].append(r)
    rows = math.ceil(len(colors) / 5)
    fig, axes = grid_axes(len(tasks), ncols)
    for ax, (task, members) in zip(axes, tasks.items()):
        metric = plot_curve(ax, members, colors)
        style(ax, task_name(task), 'Training step', METRIC_LABEL.get(metric, metric))
        # Same curve on its own, for slides and per-env inspection.
        single, sax = plt.subplots(figsize=(6, 4.2 + 0.25 * math.ceil(len(members) / 5)))
        plot_curve(sax, members, colors)
        style(sax, task_name(task), 'Training step', METRIC_LABEL.get(metric, metric))
        legend(single, {l: colors[l] for l in members})
        save(single, out / 'learning_curves' / f'{task_name(task)}.png', math.ceil(len(members) / 5) + 1)
    fig.suptitle('Evaluation during training (mean ± s.e. over seeds)', fontsize=11)
    legend(fig, colors)
    save(fig, out / 'learning_curves.png', rows)


def plot_final(runs, colors, out):
    tasks = list(dict.fromkeys(r['task'] for r in runs))
    labels = list(colors)
    scores = defaultdict(dict)  # (task, label) -> {seed: (score, complete)}
    for r in runs:
        if r['final']:
            scores[r['task'], r['label']][r['seed']] = (r['final']['score'], r['complete'])
    metrics = {r['final']['metric'] for r in runs if r['final']}
    groups = tasks + (['Mean over envs'] if len(tasks) > 1 and len(metrics) == 1 else [])
    width = 0.8 / len(labels)
    fig, ax = plt.subplots(figsize=(max(8., 0.24 * len(labels) * len(groups) + 2.5), 4.6 + 0.25 * math.ceil(len(labels) / 5)))
    table = []
    for g, group in enumerate(groups):
        for i, label in enumerate(labels):
            if group in tasks:
                values = [scores[group, label][k] for k in sorted(scores.get((group, label), {}))]
            else:  # Per-seed mean over envs; only seeds present in every env.
                per_task = [scores.get((t, label), {}) for t in tasks]
                common = set.intersection(*(set(p) for p in per_task))
                values = [(np.mean([p[k][0] for p in per_task]), all(p[k][1] for p in per_task))
                          for k in sorted(common)]
            if not values:
                continue
            x = g + (i - (len(labels) - 1) / 2) * width
            v = np.array([s for s, _ in values])
            se = v.std(ddof=1) / math.sqrt(len(v)) if len(v) > 1 else 0.
            ax.bar(x, v.mean(), width * 0.92, color=colors[label], edgecolor='white', linewidth=0.5,
                   yerr=se, error_kw=dict(ecolor='#52514e', elinewidth=0.8, capsize=1.5))
            jitter = np.linspace(-0.2, 0.2, len(v)) * width if len(v) > 1 else [0.]
            for (s, done), dx in zip(values, jitter):
                ax.scatter(x + dx, s, s=9, zorder=3, linewidths=0.7, edgecolors='#0b0b0b',
                           facecolors='#0b0b0b' if done else 'white')
            table.append(dict(env=task_name(group) if group in tasks else group, agent=label,
                              mean=v.mean(), se=se, n_seeds=len(v),
                              n_complete=sum(done for _, done in values),
                              seeds=' '.join(f'{s:.4g}' for s in v)))
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([task_name(t) if t in tasks else t for t in groups], rotation=20, ha='right', fontsize=8)
    ylabel = METRIC_LABEL.get(*metrics, 'Score') if len(metrics) == 1 else 'Score (' + ', '.join(sorted(metrics)) + ')'
    style(ax, 'Final evaluation (mean ± s.e. over seeds; dots = seeds, hollow = unfinished run)', None, ylabel)
    legend(fig, colors)
    save(fig, out / 'final_evaluation.png', math.ceil(len(labels) / 5))
    with open(out / 'final_scores.csv', 'w', newline='') as handle:
        writer = csv.DictWriter(handle, ['env', 'agent', 'mean', 'se', 'n_seeds', 'n_complete', 'seeds'])
        writer.writeheader()
        writer.writerows(table)
    print(out / 'final_scores.csv')


def plot_diagnostics(runs, colors, out, window):
    tasks = list(dict.fromkeys(r['task'] for r in runs))
    present = [d for d in DIAGNOSTICS if any(k in rec for r in runs for rec in r['diagnostics'] for k in d[1])]
    if not present:
        return
    fig, axes = plt.subplots(len(present), len(tasks), figsize=(3.3 * len(tasks), 2.4 * len(present) + 0.9),
                             squeeze=False)
    for col, task in enumerate(tasks):
        members = defaultdict(list)
        for r in runs:
            if r['task'] == task:
                members[r['label']].append(r)
        for row, (name, keys, log) in enumerate(present):
            ax = axes[row, col]
            for label, seeds in members.items():
                series = [{rec['step']: v for rec in r['diagnostics'] for v in [next((rec[k] for k in keys if k in rec), None)]
                           if isinstance(v, (int, float)) and math.isfinite(v)} for r in seeds]
                series = [s for s in series if s]
                if not series:
                    continue
                steps, mean, _ = mean_se(series)
                ax.plot(steps, smooth(mean, window), color=colors[label], linewidth=1.2)
            if log and all(min(l.get_ydata(), default=1) > 0 for l in ax.lines) and ax.lines:
                ax.set_yscale('log')
                ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            step_axis(ax)
            style(ax, task_name(task) if row == 0 else None, 'Training step' if row == len(present) - 1 else None,
                  name if col == 0 else None)
    fig.suptitle(f'Training diagnostics (seed mean, moving average over {window} logs)', fontsize=11)
    legend(fig, colors)
    save(fig, out / 'diagnostics.png', math.ceil(len(colors) / 5))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('study', type=Path)
    parser.add_argument('--out', type=Path, help='default: STUDY/plots')
    parser.add_argument('--smooth', type=int, default=10, help='diagnostics moving-average window (log entries)')
    parser.add_argument('--ncols', type=int, default=4, help='env panels per row of learning_curves.png')
    args = parser.parse_args()
    study = args.study.expanduser().resolve()
    out = (args.out or study / 'plots').expanduser().resolve()
    runs = [r for r in load_runs(study) if r['evals'] or r['diagnostics']]
    if not runs:
        raise SystemExit(f'No logged runs under {study}')
    colors = colors_for(runs)
    plot_learning_curves(runs, colors, out, args.ncols)
    plot_final(runs, colors, out)
    plot_diagnostics(runs, colors, out, args.smooth)


if __name__ == '__main__':
    main()
