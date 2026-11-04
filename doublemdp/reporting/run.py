"""Single-run adapter for the same table, plot, and video exporter as studies."""
import json
from pathlib import Path

from .study import summarize, atomic_write


def report_run(directory):
    directory = Path(directory).expanduser().resolve()
    config = json.loads((directory / 'config.json').read_text())
    data = config.get('data', {})
    task = data.get('canonical_task_id') or data.get('id') or config.get('env', 'unknown')
    report_dir = directory / 'report'
    report_dir.mkdir(parents=True, exist_ok=True)
    plan = dict(jobs=[dict(id=directory.name, task=task, method=config['method'], seed=config['seed'],
        suite=task.split(':', 1)[0], output=str(directory), config_path=str(directory / 'config.json'))])
    path = report_dir / 'plan.json'
    atomic_write(path, json.dumps(plan, indent=2) + '\n')
    summarize(path)
    return report_dir / 'exports/index.html'
