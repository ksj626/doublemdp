"""One explicit registry for strictly offline baselines and custom methods."""
from __future__ import annotations
import copy
import importlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHODS = ('bc', 'iql', 'rebrac', 'dac', 'diffusion_ql', 'idql', 'qsm_offline_port',
           'bdpo', 'ifql', 'fql', 'qam', 'qflow', 'rql', 'adjointer')
RQL_METHODS = ('rql', 'adjointer')
PROTOCOLS = ('native_reproduction', 'established_or_new_port', 'controlled_comparison')


def method_spec(name):
    return _method_spec(name, ())


def _method_spec(name, ancestors):
    if name in ancestors: raise ValueError(f'Cyclic method inheritance: {ancestors + (name,)}')
    if name not in METHODS: raise ValueError(f'Unknown method {name}; registered methods: {METHODS}')
    path = ROOT/'configs/methods'/f'{name}.json'
    if not path.exists():
        raise NotImplementedError(f'{name} is a declared target whose implementation metadata is not ready')
    spec = json.loads(path.read_text())
    if spec.get('extends'):
        spec = merge_config(_method_spec(spec['extends'], ancestors + (name,)), spec)
        # Inherited task hyperparameters must retain the custom method identity.
        spec['agent']['agent_name'] = name
        for task in spec.get('task_overrides', {}).values():
            if 'agent_name' in task.get('agent', {}): task['agent']['agent_name'] = name
    if spec.get('metadata', {}).get('strict_offline') is not True:
        raise ValueError(f'{name} does not declare strict offline optimization')
    return spec


def merge_config(base, overrides):
    result = copy.deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge_config(result[key], value)
        else: result[key] = copy.deepcopy(value)
    return result


def agent_class(method, source_variant=None):
    spec = method_spec(method)
    entry = spec['entry_point']
    if source_variant:
        variant = spec.get('variants', {}).get(source_variant)
        if variant is None:raise ValueError(f'Unknown {method} source variant: {source_variant}')
        entry = variant.get('entry_point', entry)
    module, symbol = entry.split(':', 1)
    return getattr(importlib.import_module(module), symbol)


def create(method, seed, observations, actions, config, source_variant=None):
    if isinstance(observations, dict) and method in (*RQL_METHODS, 'bdpo'):
        from .agents.common.images import image_agent_class
        return image_agent_class(method).create(seed, observations, actions, config)
    return agent_class(method, source_variant).create(seed, observations, actions, config)


def backend(method):
    return method_spec(method)['backend']


def resolved_agent_config(method, overrides, task=None, source_variant=None):
    spec = method_spec(method)
    if source_variant in spec.get('variants', {}):
        spec = merge_config(spec, spec['variants'][source_variant])
    result = copy.deepcopy(spec['agent'])
    if task:
        task_config = spec.get('task_overrides', {}).get(task, {})
        result = merge_config(result, task_config.get('agent', task_config))
    return merge_config(result, overrides)
