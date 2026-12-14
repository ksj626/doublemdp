"""Harness interface for E_DMD; the objective is in native.py."""
from typing import ClassVar

from ..adapters import FlowAdapter
from ..dmd import one_step_cost


class EDMDAgent(FlowAdapter):
    method: ClassVar[str] = 'e_dmd'

    def inference_cost(self, **kwargs):
        return one_step_cost(self)
