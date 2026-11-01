"""Silent progress adapter; numerical sampler is unchanged."""
class Silent:
    def __init__(self, *args, **kwargs): pass
    def update(self, *args, **kwargs): pass
    def close(self): pass
Progress = Silent
