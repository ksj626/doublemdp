"""Harness interface for Direct_DMD; the objective is in native.py."""
from typing import ClassVar

from ..adapters import FlowAdapter
from ..dmd import one_step_cost


class DirectDMDAgent(FlowAdapter):
    method: ClassVar[str] = 'direct_dmd'

    def batch_requirements(self):
        """C2 fits its value on an independent batch; C1 needs only one."""
        if self.config['value_backup'] != 'intermediate':
            return None
        return dict(actor=self.config['batch_size'], value=self.config['batch_size'])

    def update(self, batch):
        if 'actor' not in batch:
            return super().update(batch)
        native, metrics = self.native.update(self.prepare_batch(batch['actor']), self.prepare_batch(batch['value']))
        return self.replace(native=native), metrics

    def inference_cost(self, **kwargs):
        return one_step_cost(self)
