"""Held-out simulator randomness must be reproducible and caller-independent."""
import copy
import json
import pickle
import random
from types import SimpleNamespace

import numpy as np
import pytest

from doublemdp.evaluate import _isolated_evaluation_rng, _rng_state, evaluate_agent, evaluate_rollouts
from doublemdp.benchmarks.bridge import ProcessEnv


class Space:
    low=np.array([-1.],np.float32);high=-low
    def __init__(self,kind):
        self.kind=kind
        self._np_random=None if kind=='none' else np.random.RandomState(19) if kind=='legacy' else np.random.default_rng(19)
    @property
    def np_random(self):
        if self._np_random is None:self.seed(None)
        return self._np_random
    def seed(self,seed):
        self._np_random=np.random.RandomState(seed) if self.kind=='legacy' else np.random.default_rng(seed)
    def sample(self):return np.asarray(self.np_random.uniform(-1,1,size=1),np.float32)


class Env:
    def __init__(self,kind='generator'):self.action_space=Space(kind)
    def observation(self):return np.array([np.random.uniform(),random.random(),self.action_space.sample()[0]],np.float32)
    def reset(self,seed=None):self.steps=0;return self.observation(),{}
    def step(self,action):
        self.steps+=1
        return self.observation(),float(action[0]),self.steps==3,False,{'success':0.}


class Policy:
    def sample_actions(self,observations,seed=None,**kwargs):
        return np.asarray(observations)[:,:1]+np.random.RandomState(seed).uniform(-.2,.2,size=(len(observations),1))
    def inference_cost(self):return dict(candidate_count=1,nfe=1)


def snapshot(env):
    return pickle.dumps((np.random.get_state(),random.getstate(),_rng_state(env.action_space._np_random)))


@pytest.mark.parametrize('kind',['none','generator','legacy'])
@pytest.mark.parametrize('failure',[False,True])
def test_caller_domains_and_original_space_object_restore_on_success_or_exception(tmp_path,kind,failure):
    env=Env(kind);np.random.seed(728);random.seed(962)
    original=env.action_space._np_random;before=snapshot(env)
    class MaybeFail(Policy):
        def sample_actions(self,*args,**kwargs):
            np.random.uniform();random.random();env.action_space.sample()
            if failure:raise RuntimeError('deliberate sampler failure')
            return super().sample_actions(*args,**kwargs)
    config=dict(method='bc',output=str(tmp_path),record_video=False,eval_episodes=2)
    if failure:
        with pytest.raises(RuntimeError,match='deliberate'):
            evaluate_rollouts(MaybeFail(),config,env,seed=123)
    else:evaluate_rollouts(MaybeFail(),config,env,seed=123)
    assert env.action_space._np_random is original
    assert snapshot(env)==before


def test_repeat_same_seed_ignores_callers_random_streams(tmp_path):
    env=Env();paths=[]
    for repeat in range(2):
        np.random.seed(11+repeat);random.seed(71+repeat);env.action_space.seed(91+repeat)
        path=tmp_path/str(repeat);paths.append(path)
        evaluate_rollouts(Policy(),dict(method='bc',output=str(path),record_video=False,eval_episodes=2),env,seed=1337)
    with np.load(paths[0]/'evaluation/step_000000000.trajectories.npz') as a,np.load(paths[1]/'evaluation/step_000000000.trajectories.npz') as b:
        for key in ('observations','next_observations','normalized_actions','raw_actions','executed_actions','rewards'):
            np.testing.assert_array_equal(a[key],b[key])
    metadata=json.loads((paths[0]/'evaluation/step_000000000.json').read_text())
    assert metadata['evaluation_rng_protocol']=='isolated_all_domains_v2'


def test_saved_global_and_action_space_reset_domains_replay_exactly():
    env=Env();before=snapshot(env);space_rng=env.action_space._np_random
    with _isolated_evaluation_rng(env,37):
        env.observation()  # Model a preceding episode consuming all domains.
        saved=dict(global_numpy_rng=copy.deepcopy(np.random.get_state()),python_rng=random.getstate(),
                   action_space_rng=_rng_state(env.action_space.np_random))
        expected=np.stack([env.observation(),env.observation()])
    with _isolated_evaluation_rng(env,999,saved):
        actual=np.stack([env.observation(),env.observation()])
    np.testing.assert_array_equal(actual,expected)
    assert env.action_space._np_random is space_rng and snapshot(env)==before


@pytest.mark.parametrize('cleanup_failure',[False,True])
def test_remote_scope_cleanup_and_caller_restore_even_if_remote_end_fails(cleanup_failure):
    class Remote(Env):
        def begin_evaluation_rng(self,seed):self.events=[('begin',seed)];return 8
        def end_evaluation_rng(self,token):
            self.events.append(('end',token))
            if cleanup_failure:raise RuntimeError('remote cleanup failure')
    env=Remote();before=snapshot(env);original=env.action_space._np_random
    with pytest.raises(RuntimeError,match='remote cleanup' if cleanup_failure else 'rollout failure'):
        with _isolated_evaluation_rng(env,45):
            env.observation();raise RuntimeError('rollout failure')
    assert env.events==[('begin',45),('end',8)]
    assert snapshot(env)==before and env.action_space._np_random is original


def test_bridge_rng_scope_rpc_and_dead_worker_cleanup():
    bridge=ProcessEnv.__new__(ProcessEnv);calls=[]
    bridge.process=SimpleNamespace(poll=lambda:None)
    def request(operation,**kwargs):calls.append((operation,kwargs));return 6
    bridge._request=request
    assert bridge.begin_evaluation_rng(42)==6
    bridge.end_evaluation_rng(6)
    assert calls==[('begin_evaluation_rng',{'seed':42}),('end_evaluation_rng',{'token':6})]
    bridge.process=SimpleNamespace(poll=lambda:1);bridge.end_evaluation_rng(6)
    assert len(calls)==2


@pytest.mark.parametrize('failure_at',[None,'constructor','close'])
def test_complete_evaluation_restores_globals_including_constructor_and_close(tmp_path,monkeypatch,failure_at):
    class Owned(Env):
        def close(self):
            np.random.uniform();random.random()
            if failure_at=='close':raise RuntimeError('deliberate close failure')
    def construct(*args):
        np.random.uniform();random.random()
        if failure_at=='constructor':raise RuntimeError('deliberate constructor failure')
        return Owned()
    monkeypatch.setattr('doublemdp.evaluate._make_evaluation_env',construct)
    before=pickle.dumps((np.random.get_state(),random.getstate()))
    config=dict(method='bc',output=str(tmp_path),record_video=False,eval_episodes=1)
    if failure_at:
        with pytest.raises(RuntimeError,match='deliberate'):
            evaluate_agent(Policy(),config,{})
    else:evaluate_agent(Policy(),config,{})
    assert before==pickle.dumps((np.random.get_state(),random.getstate()))


def test_genuine_antmaze_same_seed_observations_and_actions(tmp_path):
    pytest.importorskip('ogbench')
    from doublemdp.benchmarks.ogbench import make_eval_env
    from gymnasium.wrappers import TimeLimit
    env=TimeLimit(make_eval_env('ogbench:antmaze-medium-navigate-singletask-task1-v0'),max_episode_steps=4)
    class AntPolicy(Policy):
        def sample_actions(self,observations,seed=None,**kwargs):
            count=len(observations);dim=env.action_space.shape[0]
            return np.tanh(observations[:,:dim])*.1+np.random.RandomState(seed).normal(size=(count,dim))*.01
    try:
        paths=[]
        for repeat in range(2):
            np.random.seed(15+repeat);random.seed(25+repeat);env.action_space.seed(35+repeat)
            original=env.action_space._np_random;before=snapshot(env)
            path=tmp_path/str(repeat);paths.append(path)
            evaluate_rollouts(AntPolicy(),dict(method='bc',output=str(path),record_video=False,eval_episodes=2),env,seed=91273)
            assert env.action_space._np_random is original and snapshot(env)==before
        with np.load(paths[0]/'evaluation/step_000000000.trajectories.npz') as a,np.load(paths[1]/'evaluation/step_000000000.trajectories.npz') as b:
            assert len(a['observations'])==8
            for key in ('observations','next_observations','raw_actions','executed_actions','rewards'):
                np.testing.assert_array_equal(a[key],b[key])
    finally:env.close()
