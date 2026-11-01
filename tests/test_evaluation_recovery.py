"""Evaluation is recoverable work even after the final optimizer update."""
import json
import numpy as np
import pytest
from doublemdp.data import save_dataset
from doublemdp.logging import load_checkpoint,save_checkpoint


class Agent:
    def __init__(self,updates=0):self.updates=updates;self.counters={'updates':updates,'actor_updates':updates}
    def update(self,batch):
        self.updates+=1;self.counters={'updates':self.updates,'actor_updates':self.updates};return self,{'loss':1.}
    def state_dict(self):return {'updates':self.updates}


def setup(tmp_path,monkeypatch):
    from doublemdp import train
    data=tmp_path/'data.npz';n=4
    save_dataset(data,dict(observations=np.zeros((n,2)),next_observations=np.ones((n,2)),actions=np.zeros((n,1)),rewards=np.zeros(n),masks=np.ones(n),terminals=np.array([0,0,0,1])),{})
    config=dict(method='bc',env='unused',profile='integration_smoke',strict_offline=True,dataset=str(data),output=str(tmp_path/'run'),steps=2,batch_size=2,seed=0,eval_episodes=3,eval_interval=2,agent={})
    monkeypatch.setattr(train,'create_agent',lambda *_:Agent())
    monkeypatch.setattr(train,'restore_agent',lambda state,*_:Agent(state['updates']))
    return train,config


@pytest.mark.parametrize('crash',['evaluation','selection_commit'])
def test_final_evaluation_recovers_without_retraining_or_duplicate_episodes(tmp_path,monkeypatch,crash):
    from doublemdp import evaluate
    from doublemdp.experiments.selection import SelectionTracker
    train,config=setup(tmp_path,monkeypatch);calls=[];commits=[]
    original=SelectionTracker.record_evaluation
    def evaluator(*args,**kwargs):
        calls.append(kwargs['step'])
        if crash=='evaluation' and len(calls)==1:raise RuntimeError('interrupted rollout')
        return dict(return_mean=1.,eval_interactions=9.)
    def record(self,*args,**kwargs):
        commits.append(args[0])
        if crash=='selection_commit' and len(commits)==1:raise RuntimeError('interrupted selection commit')
        return original(self,*args,**kwargs)
    monkeypatch.setattr(evaluate,'evaluate_agent',evaluator);monkeypatch.setattr(SelectionTracker,'record_evaluation',record)
    with pytest.raises(RuntimeError,match='interrupted'):train.run(config)
    checkpoint=tmp_path/'run/checkpoint.pkl';assert load_checkpoint(checkpoint)['step']==2
    train.run(config,str(checkpoint))
    saved=load_checkpoint(checkpoint)
    assert saved['step']==2 and saved['agent']['updates']==2
    assert len(saved['selection']['records'])==1
    assert len(calls)==(2 if crash=='evaluation' else 1)
    assert json.loads((tmp_path/'run/protocol_evaluation.json').read_text())['complete']


def test_online_checkpoint_cannot_be_relabelled_offline(tmp_path,monkeypatch):
    from doublemdp import evaluate
    train,config=setup(tmp_path,monkeypatch)
    monkeypatch.setattr(evaluate,'evaluate_agent',lambda *a,**k:{'return_mean':0.})
    train.run(config);path=tmp_path/'run/checkpoint.pkl';state=load_checkpoint(path)
    state['online_interactions']=1;save_checkpoint(path,state)
    with pytest.raises(ValueError,match='online training interactions'):train.run(config,str(path))
