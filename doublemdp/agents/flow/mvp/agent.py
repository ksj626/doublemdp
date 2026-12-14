"""Strictly offline adapter for Mean Velocity Policy."""
from typing import ClassVar

from ..adapters import FlowAdapter


class MVPAgent(FlowAdapter):
    method: ClassVar[str] = 'mvp'
    batch_kind: ClassVar[str] = 'qam_sequence'

    def inference_cost(self, **kwargs):
        count = self.config['actor_num_samples']
        return dict(candidate_count=count, actor_calls=1, nfe=count, critic_evaluations=count,
                    critic_ensemble_size=self.config['num_qs'], action_chunk_length=self.action_chunk_length)
