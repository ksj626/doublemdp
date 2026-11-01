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


@pytest.mark.parametrize('crash',['evaluation','journal_commit','log_commit','selection_commit'])
def test_final_evaluation_recovers_without_retraining_or_duplicate_episodes(tmp_path,monkeypatch,crash):
    from doublemdp import evaluate
    from doublemdp.experiments.selection import SelectionTracker
    train,config=setup(tmp_path,monkeypatch);calls=[];commits=[];writes=[]
    original=SelectionTracker.record_evaluation
    original_write=train.write_json
    original_log=train.Logger.log
    def write(path,value):
        original_write(path,value)
        if 'evaluation_records' in str(path):
            writes.append(str(path))
            if crash=='journal_commit' and len(writes)==1:raise RuntimeError('interrupted after journal commit')
    def log(self,step,metrics,**kwargs):
        value=original_log(self,step,metrics,**kwargs)
        if kwargs.get('phase')=='evaluation':
            writes.append('log')
            if crash=='log_commit' and writes.count('log')==1:raise RuntimeError('interrupted after log commit')
        return value
    def evaluator(*args,**kwargs):
        calls.append(kwargs['step'])
        if crash=='evaluation' and len(calls)==1:raise RuntimeError('interrupted rollout')
        return dict(return_mean=1.,eval_interactions=9.)
    def record(self,*args,**kwargs):
        commits.append(args[0])
        if crash=='selection_commit' and len(commits)==1:raise RuntimeError('interrupted selection commit')
        return original(self,*args,**kwargs)
    monkeypatch.setattr(evaluate,'evaluate_agent',evaluator);monkeypatch.setattr(SelectionTracker,'record_evaluation',record)
    monkeypatch.setattr(train,'write_json',write);monkeypatch.setattr(train.Logger,'log',log)
    with pytest.raises(RuntimeError,match='interrupted'):train.run(config)
    checkpoint=tmp_path/'run/checkpoint.pkl';assert load_checkpoint(checkpoint)['step']==2
    train.run(config,str(checkpoint))
    saved=load_checkpoint(checkpoint)
    assert saved['step']==2 and saved['agent']['updates']==2
    assert len(saved['selection']['records'])==1
    assert len(calls)==(2 if crash=='evaluation' else 1)
    assert json.loads((tmp_path/'run/protocol_evaluation.json').read_text())['complete']
    rows=[json.loads(line) for line in (tmp_path/'run/metrics.jsonl').read_text().splitlines()]
    evaluations=[row for row in rows if row['phase']=='evaluation']
    assert len(evaluations)==1 and evaluations[0]['eval_interactions']==9
    assert json.loads((tmp_path/'run/evaluation_2.json').read_text())['return_mean']==1
    journal=json.loads((tmp_path/'run/evaluation_records/step_000000002_candidate_native.json').read_text())
    assert evaluations[0]['time']==journal['completed_at']


def test_online_checkpoint_cannot_be_relabelled_offline(tmp_path,monkeypatch):
    from doublemdp import evaluate
    train,config=setup(tmp_path,monkeypatch)
    monkeypatch.setattr(evaluate,'evaluate_agent',lambda *a,**k:{'return_mean':0.})
    train.run(config);path=tmp_path/'run/checkpoint.pkl';state=load_checkpoint(path)
    state['online_interactions']=1;save_checkpoint(path,state)
    with pytest.raises(ValueError,match='online training interactions'):train.run(config,str(path))


def test_evaluation_keeps_exact_configuration_revision_after_extension(tmp_path,monkeypatch):
    from doublemdp import evaluate
    from doublemdp.data import file_sha256
    train,config=setup(tmp_path,monkeypatch);references=[]
    def evaluator(agent,current,*args,**kwargs):
        path=current['config_reference']
        references.append((path,file_sha256(path),json.loads(open(path).read())['steps']))
        return {'return_mean':0.}
    monkeypatch.setattr(evaluate,'evaluate_agent',evaluator)
    train.run(config);train.run(dict(config,steps=4),str(tmp_path/'run/checkpoint.pkl'))
    assert [row[2] for row in references]==[2,4]
    assert references[0][0]!=references[1][0]
    for path,sha,_ in references:assert file_sha256(path)==sha
