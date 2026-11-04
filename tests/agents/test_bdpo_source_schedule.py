"""Execute the actual upstream loop and compare phase, scan, and eval ordering."""
import ast
import copy
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

from doublemdp.agents.diffusion.bdpo.schedule import source_loop_settings
from doublemdp.experiments.configuration import resolve_config
from doublemdp.experiments.preprocessing import prepare_source
from doublemdp.experiments.selection import SelectionTracker
from doublemdp.train import sample_batch
from tests.data.test_preprocessing import source


class Agent:
    def __init__(self, pretrain):
        self.pretrain=pretrain;self._is_pretraining=True
        self._n_pretraining_steps=self._n_training_steps=0;self.updates=[]
    def prepare_training(self):self._is_pretraining=False
    def pretrain_step(self,batch,step):
        self.updates.append(('bc',step,batch['observations'].copy()))
        self._n_pretraining_steps+=1
        return {}
    def train_step(self,batch,step):
        self.updates.append(('rl',step,batch['observations'].copy()))
        self._n_training_steps+=1
        return {}
    def compute_statistics(self,batch):return None
    def update(self,batch):
        if self._is_pretraining:
            self.pretrain_step(batch,self._n_pretraining_steps)
            if self._n_pretraining_steps==self.pretrain:self.prepare_training()
        else:self.train_step(batch,self._n_training_steps)


def test_upstream_inclusive_loop_statistics_scan_and_resume(tmp_path):
    path=Path(__file__).resolve().parents[2]/'third_party/flow-rl/examples/offline/main_d4rl.py'
    tree=ast.parse(path.read_text())
    function=next(n for c in tree.body if isinstance(c,ast.ClassDef) for n in c.body if isinstance(n,ast.FunctionDef) and n.name=='train')
    namespace={'trange':lambda n,**kwargs:range(n)}
    exec(compile(ast.Module(body=[function],type_ignores=[]),str(path),'exec'),namespace)
    agent_cfg,protocol=source_loop_settings(dict(pretrain_steps=2,train_steps=4),2)
    protocol['source_loop']['statistics_interval']=2
    cfg=dict(method='bdpo',profile='native_reproduction',agent=agent_cfg,batch_size=2,steps=8,
             eval_episodes=3,output=str(tmp_path),protocol=dict(protocol,sampling='source_scan',eval_interval=2))
    original_data=prepare_source(source(),cfg);original=Agent(3);evaluations=[]
    def evaluate(index,prefix='eval'):
        evaluations.append((original._n_pretraining_steps+original._n_training_steps,original._is_pretraining))
    workspace=NS(cfg=NS(load=None,pretrain_steps=2,train_steps=4,pretrain_only=False,
        eval=NS(interval=2,stats_interval=2),data=NS(batch_size=2),log=NS(interval=1)),
        dataset=original_data,agent=original,eval_and_save=evaluate,
        logger=NS(log_scalars=lambda *args,**kwargs:None,close=lambda:None))
    namespace['train'](workspace)
    actual_data=prepare_source(source(),cfg);actual=Agent(3);tracker=SelectionTracker(cfg);actual_evals=[]
    for step in range(9):
        if tracker.evaluation_requests(step):
            actual_evals.append((step,actual._is_pretraining))
            tracker.record_evaluation(step,{'return_mean':float(step)},episodes=3,checkpoint_sha256=str(step))
        if step==4:
            # Resume both native scan state and selection in the middle of RL.
            state=copy.deepcopy(actual_data.state_dict());actual_data=prepare_source(source(),cfg);actual_data.load_state_dict(state)
            state=copy.deepcopy(tracker.state_dict());tracker=SelectionTracker(cfg);tracker.load_state_dict(state)
        if step<8:
            actual.update(sample_batch(actual_data,cfg,actual));tracker.record_update(step+1,{})
    assert actual_evals==evaluations==[(0,True),(2,True),(3,False),(5,False),(7,False)]
    assert len(actual.updates)==len(original.updates)==8
    for got,want in zip(actual.updates,original.updates):
        assert got[:2]==want[:2];np.testing.assert_array_equal(got[2],want[2])
    assert actual_data.samples_read==original_data.samples_read==22 # 8 optimizer + 3 discarded diagnostic batches.
    result=tracker.finalize(tmp_path,8)
    assert result['complete'] and result['selected_evaluations'][0]['step']==7
    assert not tracker.evaluation_requests(8) # source does not evaluate the tail update
    smoke=SelectionTracker(dict(cfg,profile='integration_smoke',eval_interval=8,protocol=dict(cfg['protocol'],eval_interval=8)))
    assert not smoke.evaluation_requests(0) and smoke.evaluation_requests(8)


def test_full_source_loop_profile_is_explicit_and_preserves_decay():
    old=resolve_config('bdpo','d4rl:halfcheetah-medium-v2','native_reproduction')['config']
    new=resolve_config('bdpo','d4rl:halfcheetah-medium-v2','native_reproduction',source_profile='source_loop')['config']
    assert old['steps']==4000000 and old['agent']['pretrain_steps']==2000000
    assert 'source_loop' not in old['protocol']
    assert new['steps']==4000002 and new['agent']['pretrain_steps']==2000001
    assert new['agent']['train_steps']==new['agent']['critic']['lr_decay_steps']==2000000
    assert new['agent']['diffusion']['actor']['lr_decay_steps']==2000000
    assert new['protocol']['evaluation_checkpoints']==[4000001]
    assert new['protocol']['seeds']==[0,1,2,3,4]
    assert new['native_source_protocol_unchanged']
    tracker=SelectionTracker(new)
    assert all(tracker.evaluation_requests(s) for s in (0,2000000,2000001,2050001,4000001))
    assert not tracker.evaluation_requests(4000002)


def test_initial_evaluation_failure_resumes_before_first_optimizer(tmp_path,monkeypatch):
    import json
    import pytest
    from doublemdp.agents.diffusion.bdpo.agent import default_config
    from doublemdp.data import save_dataset
    from doublemdp.toy import Bandit
    from doublemdp.train import run
    from doublemdp.logging import load_checkpoint
    import doublemdp.evaluate as evaluation
    data=tmp_path/'offline.npz';save_dataset(data,Bandit().sample(64,10),{'kind':'bandit','terminal_bandit':True})
    agent=default_config('smoke');agent.update(pretrain_steps=2,train_steps=4)
    agent['critic']['q_target']='mean' # Explicit finite tiny-ensemble test profile.
    agent,protocol=source_loop_settings(agent,2);protocol['source_loop']['statistics_interval']=2
    cfg=dict(method='bdpo',profile='native_reproduction',numerical_variant='stable_zero_rho',env='bandit',strict_offline=True,seed=9,
        dataset=str(data),batch_size=2,steps=8,eval_episodes=3,eval_interval=2,save_interval=2,log_interval=2,
        output=str(tmp_path/'run'),agent=agent,protocol=dict(protocol,sampling='source_scan',eval_interval=2))
    calls=[]
    def evaluate(policy,config,metadata,step,env):
        calls.append((step,policy._n_pretraining_steps,policy._n_training_steps))
        if len(calls)==1:raise RuntimeError('injected initial evaluation interruption')
        return {'return_mean':float(step)}
    monkeypatch.setattr(evaluation,'evaluate_agent',evaluate)
    with pytest.raises(RuntimeError,match='injected initial'):run(cfg)
    checkpoint=Path(cfg['output'])/'checkpoint.pkl'
    assert load_checkpoint(checkpoint)['step']==0
    run(cfg,str(checkpoint))
    final=load_checkpoint(checkpoint)
    assert final['step']==8 and final['accounting']['source_rows_read']==22
    assert [(s,p,t) for s,p,t in calls]==[(0,0,0),(0,0,0),(2,2,0),(3,3,0),(5,3,2),(7,3,4)]
    report=json.loads((Path(cfg['output'])/'protocol_evaluation.json').read_text())
    assert report['complete'] and report['selected_evaluations'][0]['step']==7
    assert final['agent']['pretrain_counter']==3 and final['agent']['train_counter']==5
