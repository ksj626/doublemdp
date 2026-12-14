"""FBRAC agent and source kernels, imported lazily."""
from importlib import import_module


def __getattr__(name):
    if name.startswith('__'):
        raise AttributeError(name)
    return getattr(import_module(__name__ + '.agent'), name)
