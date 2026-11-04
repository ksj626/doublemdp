"""Load actual pinned reference files in isolated namespaces for parity tests.

Only imports, removed legacy JAX APIs, and obsolete Flax parameter unpacking are
adapted. Learning equations, gradients, optimizers and samplers execute upstream.
"""
import ast
import importlib.util
from pathlib import Path
import sys
import types

ROOT=Path(__file__).resolve().parents[2]


def module(name,path,changes=(),selected=None,prefix=''):
    text=Path(path).read_text()
    if selected:
        tree=ast.parse(text);lines=text.splitlines();parts=[]
        for n in tree.body:
            if getattr(n,'name',None) in selected:
                lo=min([n.lineno]+[x.lineno for x in getattr(n,'decorator_list',[])])
                parts.append('\n'.join(lines[lo-1:n.end_lineno]))
        text=prefix+'\n'+'\n\n'.join(parts)
    for old,new in changes:text=text.replace(old,new)
    obj=types.ModuleType(name);obj.__file__=str(path);sys.modules[name]=obj
    exec(compile(text,str(path),'exec'),obj.__dict__)
    return obj


def package(name):
    obj=types.ModuleType(name);obj.__path__=[];sys.modules[name]=obj


def iql_source():
    p=ROOT/'third_party/iql';package('_reference_iql')
    changes=[('from common import','from _reference_iql.common import'),
      ("_, params = variables.pop('params')","params = variables['params']"),
      ("static_argnames=('actor_def', 'distribution')","static_argnames=('actor_def',)"),
      ('jax.tree_multimap','jax.tree_util.tree_map'),
      ('import policy','from _reference_iql import policy'),('import value_net','from _reference_iql import value_net'),
      ('from actor import','from _reference_iql.actor import'),('from critic import','from _reference_iql.critic import')]
    for n in ('common','policy','value_net','actor','critic','learner'):
        obj=module('_reference_iql.'+n,p/(n+'.py'),changes)
    return obj


def rebrac_source():
    p=ROOT/'third_party/rebrac';package('_reference_rebrac')
    module('_reference_rebrac.nn',p/'src/nn.py')
    net=module('_reference_rebrac.networks',p/'src/networks.py',[('from src.nn import','from _reference_rebrac.nn import')])
    prefix='''from typing import Dict,Tuple,Any,Callable,Sequence
from copy import deepcopy
import chex,jax,optax
import jax.numpy as jnp
import numpy as np
from flax.training.train_state import TrainState
from flax.core import FrozenDict
from _reference_rebrac.networks import *
'''
    metrics=module('_reference_rebrac.metrics',p/'src/utils/common.py',selected={'Metrics'},prefix=prefix)
    return module('_reference_rebrac.algorithm',p/'src/algorithms/rebrac.py',selected={'CriticTrainState','ActorTrainState','update_actor','update_critic','update_td3','update_td3_no_targets'},prefix=prefix+'from _reference_rebrac.metrics import Metrics\n')


def dac_source():
    p=ROOT/'third_party/dac';package('_reference_dac')
    changes=[('from networks.','from _reference_dac.'),('from diffusions.utils','from _reference_dac.schedules'),
      ('from diffusions.diffusion','from _reference_dac.diffusion'),('from agents.base import Agent','class Agent: pass'),
      ('from datasets import Batch','from _reference_dac.types import Batch')]
    for n,source in [('types','networks/types.py'),('initialization','networks/initialization.py'),('model','networks/model.py'),('mlp','networks/mlp.py'),('resnet','networks/resnet.py'),('critics','networks/critics.py'),('updates','networks/updates.py'),('schedules','diffusions/utils.py'),('diffusion','diffusions/diffusion.py'),('learner','agents/dac.py')]:
        obj=module('_reference_dac.'+n,p/source,changes)
    return obj


def idql_source():
    p=ROOT/'third_party/idql';package('_reference_idql')
    for n in ('mlp','resnet','ensemble','diffusion','state_action_value','state_value'):
        module('_reference_idql.'+n,p/f'jaxrl5/networks/{n}.py',[('from jaxrl5.networks import default_init','from _reference_idql.mlp import default_init')])
    changes=[('import gym','from types import SimpleNamespace\ngym=SimpleNamespace(spaces=SimpleNamespace(Space=object,Box=object))'),
      ('from jaxrl5.agents.agent import Agent','class Agent(struct.PyTreeNode):\n    actor: TrainState\n    rng: object'),
      ('from jaxrl5.data.dataset import DatasetDict','DatasetDict=dict'),
      ('from jaxrl5.networks import MLP, Ensemble, StateActionValue, StateValue, DDPM, FourierFeatures, cosine_beta_schedule, ddpm_sampler, MLPResNet, get_weight_decay_mask, vp_beta_schedule',
       'from _reference_idql.mlp import MLP\nfrom _reference_idql.ensemble import Ensemble\nfrom _reference_idql.state_action_value import StateActionValue\nfrom _reference_idql.state_value import StateValue\nfrom _reference_idql.diffusion import DDPM, FourierFeatures, cosine_beta_schedule, ddpm_sampler, vp_beta_schedule\nfrom _reference_idql.resnet import MLPResNet')]
    return module('_reference_idql.learner',p/'jaxrl5/agents/ddpm_iql_simple/ddpm_iql_learner.py',changes)


def dql_source():
    p=ROOT/'third_party/diffusion-ql';package('_reference_dql')
    changes=[('from agents.','from _reference_dql.'),('from utils.logger import logger',''),
      ('from utils.utils import Progress, Silent','from doublemdp.agents.diffusion.diffusion_ql.core.progress import Progress, Silent')]
    for n in ('helpers','model','diffusion','ql_diffusion'):
        obj=module('_reference_dql.'+n,p/f'agents/{n}.py',changes)
    return obj


def tree_close(a,b,atol=2e-6,rtol=2e-5):
    import jax,numpy as np
    la,lb=jax.tree_util.tree_leaves(a),jax.tree_util.tree_leaves(b)
    assert len(la)==len(lb)
    for x,y in zip(la,lb):
        if isinstance(x,str): assert x==y
        else: np.testing.assert_allclose(x,y,atol=atol,rtol=rtol)


def batch():
    import numpy as np
    r=np.random.RandomState(812);o=r.normal(size=(5,3)).astype('float32');a=np.tanh(r.normal(size=(5,2))).astype('float32')
    return dict(observations=o,actions=a,next_observations=o*.7,rewards=np.array([1,-.2,.3,0,2],np.float32),masks=np.array([0,1,1,1,0],np.float32),next_actions=a*.7)
