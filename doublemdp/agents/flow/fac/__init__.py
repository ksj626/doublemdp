"""Flow Actor-Critic, with a frozen separately pretrained density model."""

def __getattr__(name):
    if name == "FACAgent":
        from .agent import FACAgent
        return FACAgent
    raise AttributeError(name)
