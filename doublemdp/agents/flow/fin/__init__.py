"""Flow inner-value learning with reverse-ODE dataset latents."""


def __getattr__(name):
    if name == 'FINAgent':
        from .agent import FINAgent
        return FINAgent
    raise AttributeError(name)
