"""Harness interface for the score-corrected fake-flow DMD; the objective is in native.py."""
from typing import ClassVar

from ..adapters import FlowAdapter
from ..dmd import one_step_cost


class FakeDMDAgent(FlowAdapter):
    method: ClassVar[str] = 'fake_dmd'

    def inference_cost(self, **kwargs):
        return one_step_cost(self)
