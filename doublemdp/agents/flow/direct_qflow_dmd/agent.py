"""Harness interface for Direct Q-Flow DMD; the objective is in native.py."""
from typing import ClassVar

from ..adapters import FlowAdapter
from ..dmd import one_step_cost


class DirectQFlowDMDAgent(FlowAdapter):
    method: ClassVar[str] = 'direct_qflow_dmd'

    def inference_cost(self, **kwargs):
        return one_step_cost(self)
