"""RQL with a QAM SDE intermediate bootstrap target; imports stay lazy."""
from importlib import import_module


def __getattr__(name):
    if name.startswith('__'):
        raise AttributeError(name)
    return getattr(import_module(__name__ + '.agent'), name)
