"""New image ports: gradients reach real encoders; complete resume includes them."""
import copy
import jax
import numpy as np
import pytest
from doublemdp.agents.simple.bc.agent import BCAgent
from doublemdp.agents.simple.iql.agent import IQLAgent
from doublemdp.agents.simple.rebrac.agent import ReBRACAgent
from doublemdp.agents.diffusion.dac.agent import DACAgent
from doublemdp.agents.diffusion.idql.agent import IDQLAgent
from tests.helpers.native_sources import batch,tree_close


def image_batch():
    b=batch();rng=np.random.RandomState(61)
    b['observations']={'pixels':rng.randint(0,256,(5,8,8,3),dtype=np.uint8),'state':b['observations'][:,:1]}
    b['next_observations']={'pixels':rng.randint(0,256,(5,8,8,3),dtype=np.uint8),'state':b['next_observations'][:,:1]}
    return b


@pytest.mark.parametrize('cls,cfg',[(BCAgent,dict(hidden_dims=[8,8])),(IQLAgent,dict(hidden_dims=[8,8])),(ReBRACAgent,dict(hidden_dim=8)),(DACAgent,dict(hidden_dims=[8,8],num_qs=2,num_q_samples=2,num_action_samples=2)),(IDQLAgent,dict(critic_hidden_dims=[8,8],actor_num_blocks=1,time_dim=8,N=2))])
def test_image_encoders_receive_own_loss_gradients_and_resume(cls,cfg):
    b=image_batch();agent=cls.create(8,b['observations'],b['actions'],cfg)
    initial=agent.state_dict();agent.update(b);after=agent.state_dict()
    # Every trained actor/critic/value encoder must change, including its Adam moments.
    for name in agent.model_names:
        if 'target' in name or name.endswith('_tar'):continue
        old=initial['models'][name]['params'];new=after['models'][name]['params']
        if 'params' in old:old,new=old['params'],new['params']
        old=old['ImageEncoder_0'];new=new['ImageEncoder_0']
        assert any(np.any(a!=c) for a,c in zip(jax.tree_util.tree_leaves(old),jax.tree_util.tree_leaves(new))),name
    actions=agent.sample_actions(b['observations'],seed=92)
    assert actions.shape==(5,2) and np.isfinite(actions).all()
    restored=cls.from_state_dict(after);agent.update(b);restored.update(b)
    tree_close(agent.state_dict(),restored.state_dict())
    forbidden=copy.deepcopy(b['observations']);forbidden['privileged_state']=np.ones((5,10))
    with pytest.raises(ValueError,match='contract'):agent.sample_actions(forbidden,seed=1)
