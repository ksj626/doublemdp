"""Harness interface for CE_DMD; the objective is in native.py."""
from typing import ClassVar

from ..adapters import FlowAdapter
from ..dmd import one_step_cost


class CEDMDAgent(FlowAdapter):
    method: ClassVar[str] = 'ce_dmd'

    def inference_cost(self, **kwargs):
        return one_step_cost(self)
