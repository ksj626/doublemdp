"""Backend-independent configuration for optional value-learning experiments.

Native kernels remain the default. These switches change value learning, not
the baseline's policy extraction, reward convention, or actor target schedule.
"""
from collections.abc import Mapping
import math

DEFAULTS = dict(
    mode='native', kappa=0.75, reference_period=1000,
    self_regularized_steps=10, self_regularized_alpha=0.7,
    self_regularized_weight=1.0,
    normalization_momentum=0.99, normalization_epsilon=0.001,
    normalization_warmup=100000,
)
MODES = ('native', 'online', 'self_regularized', 'functional_regularized', 'crossq')


def options(config):
    """Resolve ``agent.target_learning`` without importing a training backend."""
    raw = config.get('target_learning', {})
    if not isinstance(raw, Mapping):
        raise ValueError('agent.target_learning must be a mapping with a mode')
    unknown = set(raw) - DEFAULTS.keys()
    if unknown:
        raise ValueError(f'Unknown target_learning settings: {sorted(unknown)}')
    result = {**DEFAULTS, **raw}
    if result['mode'] not in MODES:
        raise ValueError(f'target_learning.mode must be one of {MODES}')
    for name in ('reference_period', 'self_regularized_steps', 'normalization_warmup'):
        value = result[name]
        if type(value) is not int or value < (0 if name == 'normalization_warmup' else 1):
            raise ValueError(f'target_learning.{name} has an invalid integer value')
    if result['mode'] == 'self_regularized' and result['self_regularized_steps'] < 2:
        raise ValueError('Self regularization requires at least two inner critic steps')
    for name in ('kappa', 'self_regularized_weight', 'normalization_epsilon'):
        value = result[name]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (name == 'normalization_epsilon' and value == 0):
            raise ValueError(f'target_learning.{name} must be finite and nonnegative (epsilon must be positive)')
    for name in ('self_regularized_alpha', 'normalization_momentum'):
        value = result[name]
        valid_range = (0 < value <= 1 if name == 'self_regularized_alpha' else 0 <= value < 1) if type(value) in (int, float) else False
        if not valid_range or not math.isfinite(value):
            raise ValueError(f'target_learning.{name} must lie in (0, 1] for alpha or [0, 1) for momentum')
    return result


def enabled(config):
    return config.get('target_learning', {}).get('mode', 'native') != 'native'
