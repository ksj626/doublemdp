"""Actual numeric-only offline update/sampling smoke; not a benchmark result."""
import argparse,json,time
from pathlib import Path
import flax,jax,numpy as np
from .adapters import FQLAgent,FBRACAgent,IFQLAgent,QAMAgent,QSMOfflineAgent,QFlowAgent,QFlowAdvancedAgent


def run(output,steps=100):
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    random=np.random.RandomState(606);n=64;actions=random.uniform(-1,1,(n,3)).astype('f')
    batch=dict(observations=random.normal(size=(n,3)).astype('f'),actions=actions,
               next_observations=np.zeros((n,3),'f'),rewards=(1-np.square(actions-.4).sum(-1)).astype('f'),masks=np.zeros(n,'f'))
    rows=[]
    for cls in [FQLAgent,FBRACAgent,IFQLAgent,QAMAgent,QSMOfflineAgent,QFlowAgent,QFlowAdvancedAgent]:
        cfg=dict(actor_hidden_dims=(32,32),value_hidden_dims=(32,32),flow_steps=4,diffusion_steps=4,time_dim=8,num_qs=3,num_ensembles=2,num_samples=4,best_of_n=1,use_time_embed=True,time_embed_dim=8,horizon_length=1)
        if cls==QSMOfflineAgent:cfg.update(inv_temp=2.,alpha=3.)
        start=time.monotonic();agent=cls.create(11,batch['observations'],actions,cfg)
        initial=jax.tree_util.tree_leaves(agent.network.params)
        for _ in range(steps):agent,metrics=agent.update(batch)
        sampled=np.asarray(agent.sample_actions(batch['observations'],724));jax.block_until_ready(agent.rng)
        assert np.all(np.isfinite(sampled)) and np.abs(sampled).max()<=1
        assert all(np.all(np.isfinite(v)) for v in metrics.values())
        delta=sum(float(np.square(np.asarray(a)-np.asarray(b)).sum()) for a,b in zip(initial,jax.tree_util.tree_leaves(agent.network.params)))**.5
        assert delta>0
        restored=cls.from_state_dict(agent.state_dict())
        np.testing.assert_array_equal(sampled,restored.sample_actions(batch['observations'],724))
        trace=agent.sample_trace(batch['observations'][0],992)
        np.testing.assert_allclose(trace['actions'],agent.sample_actions(batch['observations'][0],992),atol=3e-6,rtol=3e-6)
        np.savez_compressed(output.with_name(cls.method+'_smoke_trace.npz'),**{k:np.asarray(v) for k,v in trace.items()})
        row=dict(method=cls.method,source_commit=agent.state_dict()['source_commit'],steps=int(agent.updates),profile='small_kernel_smoke_not_native_budget',config=dict(agent.config),wall_seconds=time.monotonic()-start,parameter_l2_change=delta,metrics={k:float(v) for k,v in metrics.items()},sample_shape=list(sampled.shape),action_min=float(sampled.min()),action_max=float(sampled.max()),state_roundtrip_exact=True,training_environment_interactions=0,inference_cost=agent.inference_cost())
        rows.append(row);output.write_text(json.dumps(dict(device=str(jax.devices()[0]),runs=rows),indent=2)+'\n');print(cls.method,steps,round(row['wall_seconds'],2),flush=True)
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--steps',type=int,default=100);a=p.parse_args();run(a.output,a.steps)
