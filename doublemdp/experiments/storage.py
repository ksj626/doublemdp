"""Immutable study publication; existing studies are never silently overwritten."""
import json
from pathlib import Path


def write_plan(plan, artifacts):
    root = Path(plan['study_root'])
    plan_path = root / 'plan.json'
    if plan_path.exists():
        existing = json.loads(plan_path.read_text())
        if existing['settings_hash'] != plan['settings_hash']:
            raise ValueError('Study already exists with different settings; use a new --study-root')
        if existing['tasks'] != plan['tasks']:
            raise ValueError('A planned dataset or task selection changed; refusing to overwrite')
        for path, value in artifacts.items():
            if not path.exists() or json.loads(path.read_text()) != value:
                raise ValueError(f'Existing study artifact changed or is missing: {path}')
        return existing
    root.mkdir(parents=True, exist_ok=True)
    for path, value in artifacts.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            if json.loads(path.read_text()) != value:
                raise ValueError(f'Refusing to overwrite an existing artifact: {path}')
        else:
            with path.open('x') as stream:
                json.dump(value, stream, indent=2, allow_nan=False)
                stream.write('\n')
    protocol_path = root / 'protocol.json'
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != plan['protocol']:
        raise ValueError('Refusing to overwrite a different protocol')
    protocol_path.write_text(json.dumps(plan['protocol'], indent=2) + '\n')
    temporary = root / 'plan.json.tmp'
    temporary.write_text(json.dumps(plan, indent=2, allow_nan=False) + '\n')
    temporary.replace(plan_path)
    return plan

