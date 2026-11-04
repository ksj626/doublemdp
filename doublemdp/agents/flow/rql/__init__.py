"""Agent API and method-specific kernels; backend imports are lazy."""
from importlib import import_module


def __getattr__(name):
    if name.startswith('__'):
        raise AttributeError(name)
    if name in ('native', 'core', 'networks', 'kernels'):
        return import_module(__name__ + '.' + name)
    return getattr(import_module(__name__ + '.agent'), name)
