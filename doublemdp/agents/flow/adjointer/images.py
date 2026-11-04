"""Reuse RQL's CNN wrapper with Adjointer's bootstrap kernel and identity."""
from doublemdp.agents.common.images import RQLImageAgent
from .agent import AdjointerAgent


class AdjointerImageAgent(RQLImageAgent):
    method = 'adjointer'
    source_commit = None  # Custom code, not a published source reproduction.

    @classmethod
    def native_class(cls):
        return AdjointerAgent
