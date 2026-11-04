import jax
import numpy as np
from doublemdp.agents.diffusion.dac.agent import DACAgent
from doublemdp.agents.simple._adapter import numeric_batch
from tests.helpers.native_sources import dac_source,tree_close,batch


def test_native_dac_soft_guidance_dual_optimizer_and_sampler_parity():
    src=dac_source();b=batch();cfg=dict(hidden_dims=[16,16],num_qs=3,num_q_samples=2,num_action_samples=2,eta_lr=.003,step_start_ema=0,update_ema_every=1)
    agent=DACAgent.create(4,b['observations'],b['actions'],cfg)
    ref=src.DACLearner(b['observations'][:1],b['actions'][:1],4,**agent.config)
    for _ in range(2):
        actual=agent.update(b)[1];expected=ref.update(src.Batch(**numeric_batch(b)))
        for k,v in expected.items():np.testing.assert_allclose(actual[k],np.asarray(v).mean(),rtol=2e-5,atol=2e-6)
        for n in agent.model_names:
            tree_close(getattr(agent.native,n).params,getattr(ref,n).params)
            tree_close(getattr(agent.native,n).opt_state,getattr(ref,n).opt_state)
        tree_close(agent.native.eta,ref.eta)
    ref.rng=jax.random.PRNGKey(17)
    np.testing.assert_allclose(agent.sample_actions(b['observations'],seed=17),ref.sample_actions(b['observations'],batch_act=True),atol=2e-6)
    restored=DACAgent.from_state_dict(agent.state_dict());agent.update(b);restored.update(b)
    tree_close(agent.state_dict(),restored.state_dict())
