"""Harness interface for Paired-bootstrap DMD; the objective is in native.py."""
from typing import ClassVar

from ..adapters import FlowAdapter
from ..dmd import one_step_cost


class PairedDMDAgent(FlowAdapter):
    method: ClassVar[str] = 'paired_dmd'

    def inference_cost(self, **kwargs):
        return one_step_cost(self)
