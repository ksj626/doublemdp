"""Harness interface for the one-call shortcut policy."""
from typing import ClassVar

from ..adapters import FlowAdapter


class ShourcutAgent(FlowAdapter):
    method: ClassVar[str] = 'shourcut'
    batch_kind: ClassVar[str] = 'qam_sequence'

    def inference_cost(self, **kwargs):
        return dict(candidate_count=1, actor_calls=1, nfe=1, critic_evaluations=0,
                    critic_ensemble_size=self.config['num_qs'],
                    action_chunk_length=self.action_chunk_length)
