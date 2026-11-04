"""Checkpoint/evaluation rules from pinned sources; no return-based peak picking.

Tracker state belongs in the same checkpoint as optimizer and sampler state.
Evaluation records must carry actual episode counts and checkpoint identities.
"""
from copy import deepcopy
import json
from pathlib import Path
import numpy as np
from .configuration import config_hash


class CandidatePolicy:
    """Evaluation-only view; trained state and optimizer RNG remain untouched."""
    def __init__(self,agent,count):self.agent,self.count=agent,int(count)
    def __getattr__(self,key):return getattr(self.agent,key)
    def sample_actions(self,*args,**kwargs):
        kwargs['num_samples']=self.count
        return self.agent.sample_actions(*args,**kwargs)
    def inference_cost(self,**kwargs):return self.agent.inference_cost(num_samples=self.count)


def policy_for_request(agent,request):
    return CandidatePolicy(agent,request['candidate_count']) if request['candidate_count'] is not None else agent


class SelectionTracker:
    def __init__(self,config):
        self.config=deepcopy(config);self.method=config['method'];self.protocol=config.get('protocol',{})
        self.native=config.get('profile')=='native_reproduction';self.budget=int(config.get('steps',self.protocol.get('training_steps',0)))
        self.interval=int(self.protocol.get('eval_interval',config.get('eval_interval',self.budget or 1)))
        self.episodes=int(config.get('eval_episodes',self.protocol.get('eval_episodes',100)))
        self.rule=self.protocol.get('checkpoint_rule','final_requested_budget')
        self.testnamespace=config.get('profile')=='integration_smoke'
        self.identity=config_hash({k:v for k,v in config.items() if k not in ('output','steps','log_interval','save_interval','keep_checkpoints')})
        self.records=[];self.last_step=0;self.window_sum=0.;self.window_count=0;self.window_losses=[];self.previous_bc=100.;self.stopped=False;self.stop_step=None

    @property
    def should_stop(self):return self.stopped

    def record_update(self,step,metrics):
        step=int(step)
        if step!=self.last_step+1:raise ValueError('Selection tracker requires every actual optimizer update in order')
        self.last_step=step
        if self.native and self.method=='diffusion_ql':
            if 'bc_loss' not in metrics:raise ValueError('Native DQL selection requires every training BC loss, not sparse logs')
            value=float(metrics['bc_loss'])
            if not np.isfinite(value):raise ValueError('Nonfinite DQL BC loss')
            self.window_sum+=value;self.window_count+=1;self.window_losses.append(value)

    def _due(self,step):
        if self.native and self.method=='bdpo' and self.protocol.get('source_loop'):
            from doublemdp.agents.diffusion.bdpo.schedule import evaluation_due
            return evaluation_due(step,self.protocol['source_loop'])
        if self.native and step==1 and self.protocol.get('evaluation_at_first_update',False):return True
        if self.native and 'evaluation_step_offset' in self.protocol:
            offset=int(self.protocol['evaluation_step_offset'])
            return step==self.budget or step>=offset and (step-offset)%self.interval==0
        if self.native and self.method=='idql' and self.protocol.get('evaluation_candidate_sweep'):
            # Source loop index i is evaluated after update i+1.
            return step>1 and (step-1)%self.interval==0
        return step>0 and (step%self.interval==0 or step==self.budget)

    def evaluation_requests(self,step):
        step=int(step)
        if not self._due(step):return []
        candidates=self.protocol.get('evaluation_candidate_sweep',[None]) if self.native else [None]
        result=[]
        for count in candidates:
            suffix=f'selection/candidate_{count}' if count is not None else ''
            overrides={'eval_episodes':self.episodes}
            if suffix:overrides['output']=str(Path(self.config['output'])/suffix)
            result.append(dict(candidate_count=count,output_suffix=suffix,config_overrides=overrides))
        return result

    def record_evaluation(self,step,result,candidate_count=None,episodes=None,checkpoint_sha256=None):
        step=int(step);expected={r['candidate_count'] for r in self.evaluation_requests(step)}
        if candidate_count not in expected:raise ValueError('Evaluation step/candidate is outside the declared source protocol')
        if any(r['step']==step and r['candidate_count']==candidate_count for r in self.records):raise ValueError('Duplicate evaluation cannot silently replace an unfavorable result')
        if episodes is None:episodes=result.get('episodes')
        record=dict(step=step,candidate_count=candidate_count,episodes=episodes,checkpoint_sha256=checkpoint_sha256,metrics=deepcopy(result))
        if self.native and self.method=='diffusion_ql':
            record['bc_loss']=float(np.mean(self.window_losses)) if self.window_losses else None
            record['bc_window_updates']=self.window_count
            if self.window_count!=self.interval or len(self.window_losses)!=self.window_count:record['incomplete_training_loss_window']=True
            if self.window_count==self.interval and len(self.window_losses)==self.window_count and self.protocol.get('early_stop',False) and record['bc_loss']>self.previous_bc:
                self.stopped=True;self.stop_step=step
            if record['bc_loss'] is not None:self.previous_bc=record['bc_loss']
            self.window_sum=0.;self.window_count=0;self.window_losses=[]
        self.records.append(record)
        return deepcopy(record)

    def state_dict(self):
        return dict(identity=self.identity,records=deepcopy(self.records),last_step=self.last_step,window_sum=self.window_sum,window_count=self.window_count,window_losses=list(self.window_losses),previous_bc=self.previous_bc,stopped=self.stopped,stop_step=self.stop_step)

    def load_state_dict(self,state):
        if state['identity']!=self.identity:raise ValueError('Selection protocol changed across resume')
        if self.native and self.method=='diffusion_ql' and state.get('window_count',0) and 'window_losses' not in state:
            raise ValueError('Native DQL partial BC window lacks exact recorded losses; cannot silently reconstruct source early stopping')
        for key in ('records','last_step','window_sum','window_count','window_losses','previous_bc','stopped','stop_step'):
            setattr(self,key,deepcopy(state.get(key,[]) if key=='window_losses' else state[key]))

    def _required(self,completed_steps):
        end=self.stop_step if self.stopped and self.native and self.method=='diffusion_ql' else self.budget
        if self.native and self.method=='dac':return [(end-i*self.interval,None) for i in reversed(range(5))]
        if self.native and self.method=='diffusion_ql':return [(step,None) for step in range(self.interval,end+1,self.interval)]
        if self.native and self.method=='idql' and self.protocol.get('evaluation_candidate_sweep'):
            return [(step,count) for step in range(self.interval+1,self.budget+1,self.interval) for count in self.protocol['evaluation_candidate_sweep']]
        checkpoints=self.protocol.get('evaluation_checkpoints') if self.native else None
        return [(int(step),None) for step in (checkpoints or [self.budget])]

    @staticmethod
    def _means(records):
        keys=set.intersection(*(set(r['metrics']) for r in records)) if records else set()
        return {key:float(np.mean([r['metrics'][key] for r in records])) for key in keys
                if all(isinstance(r['metrics'][key],(int,float,np.number)) and not isinstance(r['metrics'][key],bool) for r in records)}

    def finalize(self,output,completed_steps):
        output=Path(output);output.mkdir(parents=True,exist_ok=True);required=self._required(completed_steps)
        indexed={(r['step'],r['candidate_count']):r for r in self.records};missing=[list(k) for k in required if k not in indexed]
        invalid=[]
        for key in required:
            if key not in indexed:continue
            row=indexed[key]
            if row['episodes']!=self.episodes:invalid.append(dict(key=list(key),reason='wrong or unknown actual episode count'))
            if not row['checkpoint_sha256']:invalid.append(dict(key=list(key),reason='missing checkpoint identity'))
            if row.get('incomplete_training_loss_window'):invalid.append(dict(key=list(key),reason='DQL BC window lacks every source training update'))
            if not row['metrics'] or any(not np.isfinite(value) for value in row['metrics'].values() if isinstance(value,(int,float,np.number))):invalid.append(dict(key=list(key),reason='missing/nonfinite evaluation metrics'))
        reached=completed_steps==self.budget or (self.stopped and completed_steps==self.stop_step and self.native and self.method=='diffusion_ql')
        complete=bool(required) and reached and not missing and not invalid
        selected=[];aggregates=[]
        if complete:
            rows=[indexed[key] for key in required]
            if self.native and self.method=='diffusion_ql':
                k=min(len(rows)-1,int(self.protocol.get('top_k',0)));losses=np.asarray([r['bc_loss'] for r in rows])
                rank_variant=self.protocol.get('rank_variant','source_argsort_position')
                if rank_variant=='source_argsort_position':chosen=int(np.flatnonzero(np.argsort(losses)==k)[0])
                elif rank_variant=='intended_kth_smallest':chosen=int(np.argsort(losses)[k])
                else:raise ValueError('Unknown explicit DQL rank variant')
                selected=[rows[chosen]];aggregates=[dict(candidate_count=None,metrics=deepcopy(rows[chosen]['metrics']),checkpoint_steps=[rows[chosen]['step']],rank_variant=rank_variant,top_k=k)]
            elif self.native and self.method=='idql' and self.protocol.get('evaluation_candidate_sweep'):
                # Preserve every candidate condition; source does not declare a
                # statistically legitimate best-of-test sweep winner.
                for count in self.protocol['evaluation_candidate_sweep']:
                    row=indexed[(max(s for s,c in required if c==count),count)]
                    selected.append(row);aggregates.append(dict(candidate_count=count,metrics=deepcopy(row['metrics']),checkpoint_steps=[row['step']]))
            else:
                selected=rows;aggregates=[dict(candidate_count=None,metrics=self._means(rows),checkpoint_steps=[r['step'] for r in rows])]
        result=dict(complete=complete,checkpoint_rule=self.rule,method=self.method,profile=self.config.get('profile'),
          requested_budget=self.budget,completed_steps=int(completed_steps),training_budget_complete=completed_steps==self.budget,
          native_early_stop=self.stopped,early_stop_step=self.stop_step,required_evaluations=[list(k) for k in required],
          missing_evaluations=missing,invalid_evaluations=invalid,selected_evaluations=selected,aggregates=aggregates,
          selection_uses_environment_score=False,training_seed=self.config.get('seed'),candidate_sweep_has_selected_winner=False)
        target=output/'protocol_evaluation.json';temp=target.with_suffix('.tmp');temp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');temp.replace(target)
        return result
