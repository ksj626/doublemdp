import json
import sys
import numpy as np
from doublemdp.evaluate import evaluate_agent,evaluate_rollouts,policy_actions
from doublemdp.benchmarks.common import policy_observation


class Policy:
    def __init__(self,action):self.action=np.asarray(action);self.seeds=[]
    def sample_actions(self,observations,seed=None,**kwargs):
        self.seeds.append(seed);n=len(observations['pixels']) if isinstance(observations,dict) else len(observations)
        return np.repeat(self.action[None],n,axis=0)
    def inference_cost(self):return dict(candidate_count=1,nfe=1,actor_calls=1,critic_evaluations=0)


def test_torch_generic_sampling_never_imports_jax(monkeypatch):
    import builtins
    original=builtins.__import__
    def guarded(name,*args,**kwargs):
        if name=='jax' or name.startswith('jax.'):raise AssertionError('Unnecessary JAX import in Torch evaluation')
        return original(name,*args,**kwargs)
    monkeypatch.setattr(builtins,'__import__',guarded)
    agent=Policy([.1,.2]);out=policy_actions(agent,np.zeros(3),'diffusion_ql',42)
    assert out.shape==(1,1,2) and agent.seeds==[42]
    image={'image':np.zeros((4,4,3),np.uint8),'proprio':np.zeros(2)}
    assert policy_actions(agent,image,'diffusion_ql',42).shape==(1,1,2)


def test_real_selected_rollout_video_fixed_seed_raw_clipped_actions(tmp_path):
    from gymnasium.spaces import Box
    class Env:
        action_space=Box(-1,1,(2,),np.float32)
        def reset(self,seed=None):self.seeds=getattr(self,'seeds',[])+[seed];self.n=0;return np.zeros(2),{}
        def step(self,a):self.n+=1;return np.asarray(a),float(a.sum()),self.n==2,False,{'success':float(self.n==2),'path_length':.25}
        def render(self,**kwargs):return np.full((16,16,3),self.n*50,np.uint8)
    env=Env();agent=Policy([2.,-.5]);config={'method':'bc','output':str(tmp_path),'record_video':True,'eval_episodes':3,'video_stride':1}
    result=evaluate_agent(agent,config,{},7,env)
    assert env.seeds==[20261102,20261103,20261104]
    assert result['eval_interactions']==6 and result['path_length_mean']==.5 and result['action_saturation']==.5
    video=json.load(open(tmp_path/'evaluation/step_000000007_episode0.json'))
    assert video['selected_episode']==0 and video['frames']==3 and not video['demonstration_playback']
    tape=np.load(tmp_path/'evaluation/step_000000007.trajectories.npz')
    np.testing.assert_array_equal(tape['raw_actions'][0],[2.,-.5]);np.testing.assert_array_equal(tape['executed_actions'][0],[1.,-.5])
    assert (tmp_path/'evaluation/step_000000007_episode0.mp4').stat().st_size>500


def test_dict_obs_chunks_and_inverse_normalization_once(tmp_path):
    from gymnasium.spaces import Box
    class Env:
        action_space=Box(-10,10,(2,),np.float32)
        def reset(self,seed=None):self.n=0;return {'pixels':np.zeros((4,4,3),np.uint8),'state':np.array([3.,5.])},{}
        def step(self,a):self.n+=1;self.actions=getattr(self,'actions',[])+[a];return self.reset_obs(),0.,self.n==2,False,{}
        def reset_obs(self):return {'pixels':np.zeros((4,4,3),np.uint8),'state':np.array([3.,5.])}
    class Chunk(Policy):
        def sample_actions(self,obs,seed=None,**kwargs):
            np.testing.assert_array_equal(obs['state'],[[1,2]]);return np.array([[[1,2],[3,4]]],np.float32)
    env=Env();agent=Chunk([0,0]);metadata={'observation_normalization':{'mean':[1,1],'std':[2,2]},'action_normalization':{'mean':[1,1],'std':[2,2]}}
    result=evaluate_rollouts(agent,{'method':'qam','eval_episodes':1,'output':str(tmp_path),'record_video':False},env,metadata=metadata)
    assert result['policy_calls']==1
    np.testing.assert_array_equal(env.actions,[[3,5],[7,9]])
    with np.load(tmp_path/'evaluation/step_000000000.trajectories.npz') as saved:
        np.testing.assert_array_equal(saved['normalized_actions'],[[1,2],[3,4]])
        np.testing.assert_array_equal(saved['raw_actions'],[[3,5],[7,9]])
        np.testing.assert_array_equal(saved['executed_actions'],[[3,5],[7,9]])


def test_expanded_bandit_and_navigation_env_construction():
    policy=Policy([0.,0.,0.]);result=evaluate_agent(policy,{'method':'bc','env':'bandit3d','eval_episodes':3},{'kind':'bandit3d','gap':True})
    assert result['eval_interactions']==3
    policy=Policy([0.,0.]);result=evaluate_agent(policy,{'method':'bc','env':'complex_maze2d','eval_episodes':2,'eval_horizon':3},{'kind':'complex_maze2d','stages':2})
    assert result['eval_interactions']==6 and result['success']==0


def test_unknown_success_is_null_and_first_failure_is_prespecified(tmp_path):
    from gymnasium.spaces import Box
    class Env:
        action_space=Box(-1,1,(1,),np.float32)
        def reset(self,seed=None):self.seed=seed;return np.zeros(1),{}
        def step(self,action):return np.zeros(1),1.,True,False,({'success':float(self.seed==20261102)} if self.known else {})
        def render(self,**kwargs):return np.zeros((16,16,3),np.uint8)
    env=Env();env.known=False
    result=evaluate_agent(Policy([0.]),{'method':'bc','eval_episodes':1,'output':str(tmp_path/'unknown'),'record_video':False},{},env=env)
    assert 'success' not in result
    assert json.load(open(tmp_path/'unknown/evaluation/step_000000000.json'))['successes']==[None]
    env=Env();env.known=True
    evaluate_agent(Policy([0.]),{'method':'bc','eval_episodes':3,'output':str(tmp_path/'known'),'steps':4},{},4,env)
    prefix=tmp_path/'known/evaluation'
    assert (prefix/'step_000000004_episode0.mp4').exists()
    assert (prefix/'step_000000004_episode1.mp4').exists()
    assert not (prefix/'step_000000004_episode2.mp4').exists()
    assert json.load(open(prefix/'step_000000004_episode1.json'))['video_role']=='first_failure'


def test_vectorized_navigation_matches_exact_sequential_dynamics(tmp_path):
    config={'method':'bc','env':'navigation3d','eval_episodes':4,'eval_horizon':20,'record_video':False,'output':str(tmp_path/'batched')}
    metadata={'kind':'navigation3d','stages':2}
    vector=evaluate_agent(Policy([.3,.5,-.2]),config,metadata)
    config.update(vectorized_toy_evaluation=False,output=str(tmp_path/'sequential'))
    serial=evaluate_agent(Policy([.3,.5,-.2]),config,metadata)
    for key in ('return_mean','success','collisions_mean','episode_length_mean','path_length_mean','eval_interactions'):np.testing.assert_allclose(vector[key],serial[key])
    a=np.load(tmp_path/'batched/evaluation/step_000000000.trajectories.npz');b=np.load(tmp_path/'sequential/evaluation/step_000000000.trajectories.npz')
    for key in ('positions','next_positions','observations','next_observations','normalized_actions','raw_actions','executed_actions','rewards','terminated','truncated','episode_ids'):np.testing.assert_allclose(a[key],b[key])


def test_exact_loaded_checkpoint_identity_survives_mutable_latest_file(tmp_path):
    from gymnasium.spaces import Box
    class Env:
        action_space=Box(-1,1,(1,),np.float32)
        def reset(self,seed=None):return np.zeros(1),{}
        def step(self,action):return np.zeros(1),1.,True,False,{}
    selected=tmp_path/'checkpoint_000000007.pkl';selected.write_bytes(b'old selected checkpoint')
    (tmp_path/'checkpoint.pkl').write_bytes(b'newer mutable checkpoint')
    (tmp_path/'config.json').write_text('{}')
    config={'method':'bc','output':str(tmp_path),'eval_episodes':1,'record_video':False,
        'checkpoint_reference':str(selected),'_loaded_checkpoint_identity':{'sha256':'exact-hash-read-with-agent','path':str(selected)}}
    evaluate_agent(Policy([0.]),config,{},7,Env())
    artifact=json.load(open(tmp_path/'evaluation/step_000000007.json'))
    assert artifact['checkpoint_path']==str(selected)
    assert artifact['checkpoint_sha256']=='exact-hash-read-with-agent'
    assert artifact['config_sha256']
