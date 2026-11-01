#!/usr/bin/env python
"""Generate the active offline report from recorded final checkpoints."""
import argparse
from datetime import datetime
import html
import json
from pathlib import Path
from zoneinfo import ZoneInfo

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--output-root',type=Path,default=Path.home()/'doublemdp_outputs')
p.add_argument('--document',type=Path,default=Path('RESULTS.md'))
a=p.parse_args();root=a.output_root.resolve()
def read(path,default):
    return json.loads(path.read_text()) if path.exists() else default
s=read(root/'summary.json',{});runs=s.get('completed_offline_runs',[])
manifest=read(Path('configs/rql_ogbench_manifest.json'),{})
refs={t['env']:t['paper_reference'] for t in manifest.get('tasks',[])}
now=datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y-%m-%d %H:%M %Z')
lines=['# Recorded offline results',f'\nGenerated {now} from saved artifacts.',
'\nThe thirteen-method expansion is in progress. The table below contains completed prior RQL/BDPO experiments; these do not establish completion of the expanded benchmark, image ports, five-seed controlled protocols or new sequential toys. Raw artifacts and failed/superseded trials remain preserved.',
f'\nCompleted saved offline runs: **{len(runs)}**. Final budget checkpoints are used. Separate profiles, datasets, reward modes, sampling adapters and evaluation policies are never pooled.',
'\n| Method | Task | Profile | Seeds | Mean score | Training-seed 95% interval | Published reference |',
'|---|---|---|---:|---:|---|---|']
for g in s.get('training_seed_aggregates',[]):
    ref=refs.get(g['env']);reference=str(ref['score_percent'])+'%' if ref else 'null: no matched reference recorded'
    ci=g.get('ci95');interval='unavailable: one training seed' if ci is None else f'[{ci[0]:.4f}, {ci[1]:.4f}]'
    lines.append(f"| {g['method']} | {g['env']} | {g['profile']} | {g['n_seeds']} | {g['mean']:.4f} | {interval} | {reference} |")
lines+=['\nSuccess is a fraction; bandit scores are mean reward. Published percentages are shown explicitly. Intervals are across trained seeds, not evaluation episodes. Three-seed historical toys are diagnostic evidence, not the new five-seed controlled comparison.',
'\nNative public-code RQL uses 1M updates; the paper-table budget is separately configured at 2M. Early toy runs with omitted terminal rewards remain excluded. The original short maze is retained for regression checks and is no longer the primary sequential benchmark.',
'\n## Execution state',
'\nHistorical queue statuses are stored in `summary.json`; they do not imply a live process. On expansion startup no project trainer or supervisor was running. GPU allocation is being clarified because other users occupy the machine. Implementation and CPU checks continue independently.',
'\n## Artifacts',
f'\n[Machine-readable recorded results]({root}/summary.json) · [Offline gallery]({root}/index.html) · [Historical removal note](docs/history.md)',
'\nThe expansion will export resolved hyperparameters, parameter provenance, results, coverage and selected-video CSVs. Planned and pending rows will remain distinct from measured outcomes.']
a.document.write_text('\n'.join(lines)+'\n')
links=[('RQL continuation atlas',root/'runs/rql_maze_transition_seed0/visualizations/index.html'),('BDPO continuation atlas',root/'figures/bdpo_maze/index.html'),('Full current-code original BDPO toy',root/'runs/bdpo-original-8gaussians-official-code-seed0/index.html'),('RQL representative learning curves',root/'figures/reproduction/rql_representatives.png')]
page='<!doctype html><meta charset="utf-8"><title>doublemdp offline evidence</title><h1>Recorded offline evidence</h1><p>The expanded comparison is in progress. Historical simple-maze results are regression evidence.</p><ul>'
for label,path in links:
    if path.exists():page+=f'<li><a href="{html.escape(str(path.relative_to(root)))}">{html.escape(label)}</a></li>'
(root/'index.html').write_text(page+'</ul><a href="summary.json">Raw result summary</a>')
print(a.document.resolve())
