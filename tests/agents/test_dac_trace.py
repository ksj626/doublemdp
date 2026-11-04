import numpy as np
import pytest
from doublemdp.agents.diffusion.dac.agent import DACAgent
from doublemdp.agents.diffusion.idql.agent import IDQLAgent
from tests.helpers.native_sources import batch,tree_close


@pytest.mark.parametrize('method,sampler',[('dac','ddpm'),('dac','ddim'),('idql','ddpm')])
def test_actual_native_trace_endpoint_candidates_and_readonly_state(method,sampler):
    b=batch();cfg=dict(hidden_dims=[16,16],T=6,ddim_step=3,num_action_samples=3,num_qs=2,time_dim=8,sampler=sampler,temperature=.2)
    agent=DACAgent.create(0,b['observations'],b['actions'],cfg) if method=='dac' else IDQLAgent.create(0,b['observations'],b['actions'],dict(critic_hidden_dims=[16,16],actor_num_blocks=1,time_dim=8,T=3,N=3))
    before=agent.state_dict()
    for n in (1,3):
        expected=agent.sample_actions(b['observations'],seed=17,num_samples=n);trace=agent.sample_trace(b['observations'],seed=17,num_samples=n)
        np.testing.assert_allclose(trace['actions'],expected,rtol=2e-5,atol=2e-6)
        rows=np.arange(len(expected));np.testing.assert_array_equal(trace['trace'],trace['candidate_traces'][rows,trace['candidate_indices']])
        np.testing.assert_allclose(trace['trace'][:,-1],expected,rtol=2e-5,atol=2e-6)
        assert trace['candidate_traces'].shape[1]==n and trace['trace'].shape[1]==len(trace['native_times'])
    tree_close(agent.state_dict(),before)
