"""Reevaluate a checkpoint without overwriting its original training evidence.

The CLI executes this driver by absolute filename with the study's frozen source
on PYTHONPATH. Loading and policy evaluation therefore use that study's kernels,
including studies created before this driver existed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import hashlib
import importlib.metadata
from pathlib import Path
import sys


def evaluate_checkpoint(checkpoint, destination, *, episodes=None, seed=None, video=False):
    from doublemdp.evaluate import load_run, evaluate_agent
    from doublemdp.train import archive_config
    from doublemdp.logging import write_json

    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(f'Reevaluation destination already exists: {destination}')
    agent, config, metadata, state = load_run(checkpoint)
    config = dict(config)
    destination.mkdir(parents=True)
    config['output'] = str(destination)
    if episodes is not None:
        if episodes < 1:
            raise ValueError('episodes must be positive')
        config['eval_episodes'] = episodes
    if seed is not None:
        config['evaluation_seed'] = seed
    if video:
        config['record_video'] = True
    config.pop('config_reference', None)
    config['config_reference'] = str(archive_config(destination, config))
    write_json(destination / 'config.json', config)
    metrics = evaluate_agent(agent, config, metadata, state['step'])
    record = dict(role='separate_checkpoint_reevaluation', step=state['step'],
        training_seed=config.get('seed'), evaluation_seed=config.get('evaluation_seed'),
        requested_episodes=config.get('eval_episodes'), checkpoint=state.get('artifact_identity'),
        created_at_utc=datetime.now(timezone.utc).isoformat(), metrics=metrics,
        config_path=str(destination / 'config.json'), interpreter=sys.executable,
        driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    record['packages'] = {}
    for name in ('doublemdp', 'jax', 'jaxlib', 'torch', 'ogbench', 'mujoco'):
        try:
            record['packages'][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    write_json(destination / 'record.json', record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--destination', required=True)
    parser.add_argument('--episodes', type=int)
    parser.add_argument('--evaluation-seed', type=int)
    parser.add_argument('--record-video', action='store_true')
    args = parser.parse_args()
    result = evaluate_checkpoint(args.checkpoint, args.destination, episodes=args.episodes,
                                 seed=args.evaluation_seed, video=args.record_video)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
