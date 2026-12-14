"""One-step shortcut policy with FIN's time-conditioned TD critic."""


def __getattr__(name):
    if name == 'ShourcutAgent':
        from .agent import ShourcutAgent
        return ShourcutAgent
    raise AttributeError(name)
