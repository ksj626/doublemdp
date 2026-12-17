"""Harness interface for Flow-map value DMD; the objective is in native.py."""
from typing import ClassVar

from ..adapters import FlowAdapter
from ..dmd import one_step_cost


class FMDMDAgent(FlowAdapter):
    method: ClassVar[str] = 'fm_dmd'

    def inference_cost(self, **kwargs):
        return one_step_cost(self)
