"""Frozen-checkpoint sampler traces and bounded physical policy continuations.

The common MC quantity is unregularized sparse V^pi(s). Native heads are shown
separately: they are different objectives and are never calibrated against MC.
"""
from __future__ import annotations
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from ..logging import write_json
from ..registry import RQL_METHODS

METHODS = ('bc','iql','rebrac','dac','diffusion_ql','idql','qsm_offline_port','ifql','fql','qam','qflow','rql','bdpo','adjointer','fbrac','fac','fin','mvp','shourcut','ce_dmd','e_dmd','direct_dmd','fm_dmd','local_dmd','paired_dmd','direct_qflow_dmd','fake_dmd')
TASKS = ('bandit3d','complex_maze2d','navigation3d')
FLOW = {'qsm_offline_port','ifql','fql','qam','qflow','fbrac','fac','fin','mvp','shourcut','ce_dmd','e_dmd','direct_dmd','fm_dmd','local_dmd','paired_dmd','direct_qflow_dmd','fake_dmd'}
SINGLE_STEP = {'bc','iql','rebrac','fql','fac','mvp','shourcut','ce_dmd','e_dmd','direct_dmd','fm_dmd','local_dmd','paired_dmd','direct_qflow_dmd','fake_dmd'}
OBJECTIVES = {
    'bc':'Behavior likelihood; deterministic deployed distribution mode.',
    'iql':'Expectile value regression and advantage-weighted behavior likelihood; deterministic actor mode.',
    'rebrac':'TD3 critic with actor/target behavior regularization; deterministic actor.',
    'dac':'Diffusion actor critic with behavior-regularized native denoising objective.',
    'diffusion_ql':'Diffusion behavior loss plus Q maximization; native candidate selection.',
    'idql':'Behavior diffusion with critic-ranked candidates; native IQL expectile heads.',
    'qsm_offline_port':'Offline Q-score matching plus behavior regularization; native clipped DDPM.',
    'ifql':'Unweighted behavior flow, IQL expectile value and minimum-Q candidate selection.',
    'fql':'One-step distilled student with Q maximization and flow-distillation regularization; student deployed.',
    'fbrac':'One flow actor with behavior flow matching and Q maximization through the full Euler trajectory.',
    'fac':'Frozen behavior flow density regularizes twin critics; one-step actor distilled from the flow.',
    'mvp':'One mean-velocity step per candidate with critic selection.',
    'shourcut':'One shortcut step from noise to action, trained with inner-value guidance and an EMA teacher.',
    'ce_dmd':'One-step actor trained by DMD with a clean-Q intermediate energy and behavior/student scores.',
    'e_dmd':'One-step actor trained by DMD with an intermediate soft energy and a behavior/student classifier.',
    'direct_dmd':'One-step actor ascending one scalar fitted to the teacher-to-student log ratio in reward units.',
    'fm_dmd':'One-step generator distilled by DMD toward the behavior score tilted by the Q-Flow inner value gradient.',
    'local_dmd':'One-step time-conditioned generator matching one Q-Flow teacher step at a time (local DMD).',
    'paired_dmd':'Local DMD whose Bellman bootstrap corrects the student plug-in with the DMD pair (P5).',
    'direct_qflow_dmd':'Local DMD with one time-conditioned value trained by the P5 and logged-bridge (A2) corrections.',
    'fake_dmd':'One-step generator distilled by DMD with a score-corrected value learned along its own fake flow.',
    'fin':'Cross-transition inner-value TD from forward-noised data and ODE/SDE policy prefixes; local actor improvement.',
    'qam':'Adjoint-matching fast flow anchored to slow behavior flow; native critic targets.',
    'qflow':'Inner critic distills outer target Q after remaining flow; velocity gradient matching plus behavior flow.',
    'rql':'Reconstruction/flow matching with native expectile/pessimistic inner values.',
    'adjointer':'RQL objectives with a QAM SDE intermediate bootstrap; deployment uses the RQL EMA ODE.',
    'bdpo':'Native path-KL-regularized diffusion policy and Vt/Q0 heads.',
}


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8<<20),b''):digest.update(block)
    return digest.hexdigest()


def probe_states(task,metadata):
    from ..toys.core import Bandit3D,Navigation
    if task=='bandit3d':
        return Bandit3D(gap=metadata.get('gap',False)),np.eye(3,dtype=np.float32),None
    env=Navigation(2 if task=='complex_maze2d' else 3,metadata.get('stages',3),gamma=metadata.get('gamma',.99))
    positions=np.zeros((3,env.dimension));positions[:,0]=.4+3*np.arange(3)
    if env.stages<3:raise ValueError('Three distinct stage junctions require at least three stages')
    if not np.all(env.valid(positions)) or np.any(np.linalg.norm(positions-env.goal,axis=-1)<=env.goal_radius):
        raise ValueError('Continuation probes must be valid nonterminal states')
    return env,env.observe(positions),positions


def continuation(env,positions,policy,*,particles=12,horizon=500,seed=301103):
    """Roll out the actual policy and transitions, retaining a censored tail.

    policy(observations, seed) returns physical raw actions [batch, action_dim].
    Terminal paths freeze; fixed-batch RNG calls for them are explicitly counted.
    The one-shot unit reward implies tail <= gamma**horizon, not /(1-gamma).
    """
    positions=np.asarray(positions,float)
    if particles<2 or horizon<1:raise ValueError('Need at least two MC replicates and a positive horizon')
    if not np.all(env.valid(positions)):raise ValueError('Invalid physical probe state')
    if np.any(np.linalg.norm(positions-env.goal,axis=-1)<=env.goal_radius):raise ValueError('Terminal initial state is not a continuation probe')
    state_count=len(positions);batch=state_count*particles
    current=np.repeat(positions,particles,axis=0);active=np.ones(batch,bool)
    path=np.empty((horizon+1,batch,env.dimension));path[0]=current
    actions=np.zeros((horizon,batch,env.dimension));raw_actions=np.zeros_like(actions)
    rewards=np.zeros((horizon,batch));valid=np.zeros((horizon,batch),bool)
    discounted=np.zeros(batch);lengths=np.zeros(batch,int);rng=np.random.RandomState(seed)
    action_seeds=rng.randint(2**31-1,size=horizon);network_samples=0;steps=0
    for index in range(horizon):
        raw=np.asarray(policy(env.observe(current),int(action_seeds[index])),float)
        if raw.shape!=(batch,env.dimension) or not np.isfinite(raw).all():raise ValueError('Invalid policy action batch')
        successor,reward,_,terminal,_=env.transition(current,raw)
        raw_actions[index]=raw;actions[index]=np.clip(raw,-1,1);valid[index]=active
        rewards[index]=np.where(active,reward,0);discounted+=env.gamma**index*rewards[index]
        lengths+=active;current=np.where(active[:,None],successor,current);active&=~terminal
        path[index+1]=current;steps=index+1;network_samples+=batch
        if not active.any():
            path[index+2:]=current
            break
    tail=np.where(active,env.gamma**horizon,0.)
    def group(x):return np.asarray(x).reshape(state_count,particles)
    values=group(discounted);tails=group(tail)
    metadata=dict(quantity='Unregularized sparse V^pi(s), estimated by actual frozen-policy continuation',
        gamma=env.gamma,particles=particles,horizon=horizon,seed=seed,
        mean=values.mean(1).tolist(),mc_standard_error=(values.std(1,ddof=1)/np.sqrt(particles)).tolist(),
        censored_fraction=group(active).mean(1).tolist(),tail_upper_bound_mean=tails.mean(1).tolist(),
        lower_bound_mean=values.mean(1).tolist(),upper_bound_mean=(values+tails).mean(1).tolist(),
        tail_semantics=f'At most one future unit success reward: unfinished return lies in [observed return, observed return + gamma^{horizon}].',
        tail_uncertainty='Sample averages of pathwise censoring bounds, not confidence bounds on the true policy expectation; finite MC sampling uncertainty remains.',
        actual_transitions=int(valid.sum()),policy_state_samples=network_samples,masked_terminal_policy_samples=int(network_samples-valid.sum()),
        vector_steps=steps,training_environment_interactions=0,
        uncertainty='MC SE across policy-randomness replicates conditional on this one checkpoint, not training-seed uncertainty. Deterministic policies can have zero SE.',
        native_head_calibration='Not computed: native objectives, expectiles, regularization and finite-training errors are not a common MC target.')
    arrays=dict(positions=path.reshape(horizon+1,state_count,particles,env.dimension),
        raw_actions=raw_actions.reshape(horizon,state_count,particles,env.dimension),executed_actions=actions.reshape(horizon,state_count,particles,env.dimension),
        rewards=rewards.reshape(horizon,state_count,particles),valid_transitions=valid.reshape(horizon,state_count,particles),
        discounted_returns=values,censored_tail_upper_bounds=tails,lengths=group(lengths),action_seeds=action_seeds,
        state_ids=np.arange(state_count),particle_ids=np.arange(particles))
    return metadata,arrays


def native_trace(agent,method,observation,seed):
    """One real deployment draw, retaining native candidate identities."""
    obs=np.asarray(observation,dtype=np.float32)
    if method in RQL_METHODS:
        import jax
        key=jax.random.PRNGKey(seed);trace=agent.sample_trace(obs,key,num_samples=1)
        action=np.asarray(agent.sample_actions(obs,seed=key)).reshape(-1)
        end=np.asarray(trace['final_actions']).reshape(-1)
        selected=0;latents=np.asarray(trace['latents']);times=np.asarray(trace['native_times'])
        heads=np.asarray(trace['native_values']).reshape(len(times),-1).mean(-1)
    elif method=='bdpo':
        count=1 if agent._is_pretraining else agent.eval_num_samples
        trace=agent.sample_trace(obs[None],seed=seed,num_samples=count)
        action=np.asarray(agent.sample_actions(obs[None],seed=seed)).reshape(-1)
        end=np.asarray(trace['actions']).reshape(-1)
        selected=int(np.asarray(trace['selected_indices']).reshape(-1)[0])
        latents=np.asarray(trace['latents'])[:,0];times=np.asarray(trace['native_times'])
        heads=np.asarray(trace['native_values'])[:,:,0,selected,0].mean(0)
    elif method in FLOW:
        trace=agent.sample_trace(obs,seed=seed)
        action=np.asarray(agent.sample_actions(obs,seed=seed)).reshape(-1);end=np.asarray(trace['actions']).reshape(-1)
        selected=int(np.asarray(trace.get('selected_index',0)))
        latents=np.asarray(trace['latents']) if 'latents' in trace else None
        times=np.asarray(trace['times']) if 'times' in trace else None;heads=None
        if method=='qflow':
            import jax.numpy as jnp
            heads=[]
            for t,x in zip(times,latents):
                features=agent.native._get_time_features(jnp.full((len(x),1),t))
                q=agent.network.select('tc_critic')(jnp.repeat(jnp.asarray(obs)[None],len(x),0),jnp.asarray(x),features)
                heads.append(np.asarray(q).mean())
            heads=np.asarray(heads)
            trace['native_inner_values']=heads
        elif method=='fin':
            values=np.asarray(trace['native_inner_values'])
            heads=values[:,:,selected].mean(1)
    elif hasattr(agent,'sample_trace'):
        trace=agent.sample_trace(obs[None],seed=seed)
        action=np.asarray(agent.sample_actions(obs[None],seed=seed)).reshape(-1);end=np.asarray(trace['actions']).reshape(-1)
        selected=int(np.asarray(trace.get('selected_indices',trace.get('candidate_indices',0))).reshape(-1)[0])
        # Audited diffusion adapter axes are [B,candidate,inner_step,action].
        if 'candidate_traces' in trace:
            latents=np.asarray(trace['candidate_traces'])[0].transpose(1,0,2)
        else:
            latents=np.asarray(trace['trace'])[0,:,None,:]
        times=np.asarray(trace['native_times']);heads=None
    else:
        if method not in SINGLE_STEP:raise NotImplementedError(f'{method} native multistep trace instrumentation is pending')
        action=np.asarray(agent.sample_actions(obs[None],seed=seed)).reshape(-1);end=action.copy()
        trace={'actions':action};selected=0;latents=times=heads=None
    if not np.isfinite(action).all():raise ValueError('Nonfinite sampler endpoint')
    error=float(np.max(np.abs(action-end)))
    if not np.allclose(action,end,rtol=2e-5,atol=2e-5):raise AssertionError(f'{method} trace changed deployed endpoint: {error}')
    numeric={key:np.asarray(value) for key,value in trace.items() if not isinstance(value,(str,dict)) and value is not None}
    details={key:value for key,value in trace.items() if isinstance(value,(str,dict))}
    return dict(raw=action,latents=latents,times=times,selected=selected,heads=heads,numeric=numeric,error=error,details=details)


def collect(run,output,particles=12,horizon=500,mc=False,seed=301102):
    from ..evaluate import load_run,policy_actions,_observation_transform,_action_transform
    run=Path(run);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    config_bytes=(run/'config.json').read_bytes();config=json.loads(config_bytes)
    # Shared loader validates the frozen sampler's numeric AND semantic dataset
    # identity, restores preprocessing if applicable, and closes its source.
    agent,loaded_config,metadata,checkpoint=load_run(run)
    identity=checkpoint['artifact_identity']
    loaded_config=dict(loaded_config)
    for key in ('checkpoint_reference','_loaded_checkpoint_identity','config_reference'):loaded_config.pop(key,None)
    if loaded_config!=config:raise ValueError('Frozen checkpoint configuration differs from config.json')
    if int(checkpoint['step'])!=20 or config['steps']!=20:raise ValueError('This matched smoke diagnostic requires the fixed final20 checkpoint')
    if config.get('source_variant'):raise ValueError('Canonical13 diagnostics exclude additional protocol variants')
    method=config['method'];task=config['env']
    dataset_sidecar=Path(config['dataset']).with_suffix('.json')
    sidecar_sha=sha(dataset_sidecar) if dataset_sidecar.exists() else None
    env,observations,positions=probe_states(task,metadata)
    rng=np.random.RandomState(seed);keys=rng.randint(2**31-1,size=(len(observations),particles))
    raw=[];paths=[];selected=[];heads=[];extras={};errors=[];times=None;trace_details={}
    start=time.monotonic()
    for state_index,observation in enumerate(observations):
        state_raw=[];state_paths=[];state_selected=[];state_heads=[]
        transformed=_observation_transform(observation,metadata)
        for particle in range(particles):
            trace=native_trace(agent,method,transformed,int(keys[state_index,particle]))
            trace_details=trace['details']
            state_raw.append(_action_transform(trace['raw'],metadata));state_selected.append(trace['selected']);errors.append(trace['error'])
            if trace['latents'] is not None:state_paths.append(trace['latents']);times=trace['times']
            if trace['heads'] is not None:state_heads.append(trace['heads'])
            extras.update({f's{state_index}_p{particle}_{key}':value for key,value in trace['numeric'].items()})
        raw.append(state_raw);selected.append(state_selected)
        if state_paths:paths.append(state_paths)
        if state_heads:heads.append(state_heads)
    raw=np.asarray(raw);executed=np.clip(raw,-1,1)
    arrays=dict(observations=observations,raw_deployed_actions=raw,executed_actions=executed,particle_ids=np.arange(particles),
        state_ids=np.arange(len(observations)),action_seeds=keys,selected_candidate_ids=np.asarray(selected),**extras)
    if positions is not None:arrays['physical_states']=positions
    if paths:
        arrays.update(latents=np.asarray(paths),native_times=times,candidate_ids=np.arange(np.asarray(paths).shape[-2]))
    if heads:arrays['native_head_means']=np.asarray(heads)
    np.savez_compressed(output/'sampler_traces.npz',**arrays)
    record=dict(method=method,task=task,run=str(run),profile=config['profile'],checkpoint_step=20,training_seed=config['seed'],
        diagnostic_architecture=config.get('diagnostic_architecture'),
        scientific_status='20-update integration smoke; not converged results or full-budget reproduction',
        checkpoint=identity,config_sha256=hashlib.sha256(config_bytes).hexdigest(),dataset_sha256=sha(config['dataset']),
        dataset_metadata_sha256=sidecar_sha,
        dataset_identity_validation='Shared load_run restored and validated frozen checkpoint sampler numeric/semantic identity before diagnostics',
        particles=particles,probe_count=len(observations),seed=seed,objective=OBJECTIVES[method],
        native_candidate_count=int(np.asarray(paths).shape[-2]) if paths else config['agent'].get('actor_num_samples', 1),
        trace_status='native_multistep' if paths else ('deployed_one_step_student' if method=='fql' else 'single_step_policy'),
        axes='latents[state,particle,inner_step,candidate,action]; original native arrays also saved separately',
        particle_semantics='Independent deployment draws. Particle0 is fixed before evaluation; cloud contains all particles. Candidate IDs refer to within-draw native selection, not independent deployment draws.',
        latent_semantics='Actual native states with no diagnostic clipping. Flow/RQL latents are unclipped. Native diffusion kernels may clip intermediate states or x0 predictions; raw preclip proposals are only claimed when explicitly exposed.',
        executed_action_semantics='Deployed policy output after inverse action normalization, then clipped by the physical toy to[-1,1]. This is separate from inner latent state.',
        endpoint_check=dict(max_abs_error=max(errors),atol=2e-5,rtol=2e-5,comparisons=len(errors),
            independent_trace_endpoint=method not in {'bc','iql','rebrac'},
            semantics='Independent native trace/deployment comparison' if method not in {'bc','iql','rebrac'} else 'Direct single-step deployed output; no independent multistep endpoint exists'),
        native_head_semantics='Native RQL expectile/pessimistic values; BDPO remaining/future path-KL-regularized Vt/Q0; Qflow outer-target-Q distillation. None is plotted as a calibrated common MC return.',
        native_head_calibration='Not comparable across objectives; not computed.',
        candidate_selection_caveat='A selected best-of-N chain is descriptive, not a complete Markov state for a continuation or KL identity.',
        source_trace_details=trace_details,
        trace_file=str(output/'sampler_traces.npz'),trace_sha256=sha(output/'sampler_traces.npz'),training_environment_interactions=0)
    if mc:
        if positions is None:raise ValueError('Physical continuation is only defined for navigation here')
        def policy(obs,action_seed):
            result=policy_actions(agent,_observation_transform(obs,metadata),method,action_seed)
            if result.shape[1]!=1:raise ValueError('Common smoke continuation requires action chunk1')
            return _action_transform(result[:,0],metadata)
        results,tape=continuation(env,positions,policy,particles=particles,horizon=horizon,seed=seed+1)
        np.savez_compressed(output/'physical_continuations.npz',**tape)
        record['physical_mc']=dict(results,file=str(output/'physical_continuations.npz'),sha256=sha(output/'physical_continuations.npz'))
    if sha(run/'checkpoint.pkl')!=identity['sha256'] or (run/'config.json').read_bytes()!=config_bytes:raise AssertionError('Frozen run changed during diagnostic')
    if (sha(dataset_sidecar) if dataset_sidecar.exists() else None)!=sidecar_sha:raise AssertionError('Dataset semantic sidecar changed during diagnostic')
    record['elapsed_seconds']=time.monotonic()-start
    render_trace(record,arrays,output)
    record['figures']={name:dict(path=str(output/name),sha256=sha(output/name)) for name in ('native_sampler.png','native_sampler.pdf')}
    write_json(output/'diagnostics.json',record)
    return record


def render_trace(record,arrays,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    states=len(arrays['observations']);fig,axes=plt.subplots(states,3,figsize=(12,3.1*states),squeeze=False)
    for index,row in enumerate(axes):
        if 'latents' in arrays:
            times=arrays['native_times'];path=arrays['latents'][index];selected=arrays['selected_candidate_ids'][index]
            for particle in range(len(path)):
                for candidate in range(path.shape[-2]):row[0].plot(times,path[particle,:,candidate,0],color='.8',lw=.8,alpha=.6,label='cloud: all particles/candidates a0' if particle==candidate==0 else None)
            selected_slot=selected[0] if path.shape[-2]>1 else 0
            for dimension in range(path.shape[-1]):row[0].plot(times,path[0,:,selected_slot,dimension],lw=1.8,label=f'particle0 selected a{dimension}')
            row[0].set(xlabel='Native generation time (native order)',ylabel='Native latent; no added clipping')
            row[0].set_xlim(times[0],times[-1]);row[0].legend(fontsize=6)
        else:
            reason='FQL deployed one-step student; teacher flow is not deployed' if record['method']=='fql' else 'Single-step deployed policy; no native inner trajectory'
            row[0].text(.5,.5,reason,wrap=True,ha='center',va='center',transform=row[0].transAxes,fontsize=9);row[0].set_axis_off()
        final=arrays['executed_actions'][index]
        row[1].scatter(final[:,0],final[:,1],alpha=.45,label=f'all {len(final)} deployment particles')
        row[1].scatter(final[0,0],final[0,1],marker='*',s=110,color='black',label='fixed particle0')
        row[1].set(xlim=(-1.05,1.05),ylim=(-1.05,1.05),xlabel='Executed action0',ylabel='Executed action1',aspect='equal');row[1].legend(fontsize=6)
        row[1].set_title('Executed endpoint projection (a0, a1)')
        if 'native_head_means' in arrays:
            heads=arrays['native_head_means'][index]
            row[2].plot(arrays['native_times'],heads.T,color='.8',lw=.8)
            row[2].plot(arrays['native_times'],heads[0],color='C3',label='particle0 native head')
            row[2].set(xlabel='Native generation time',ylabel='Native objective-specific head');row[2].set_xlim(arrays['native_times'][0],arrays['native_times'][-1]);row[2].legend(fontsize=6)
        else:
            row[2].text(.5,.5,'No comparable native inner-value curve\nEndpoint critic scores, if exposed, remain in raw trace data.\nMC calibration is not claimed.',ha='center',va='center',transform=row[2].transAxes,fontsize=8);row[2].set_axis_off()
        row[0].set_title(f'Probe {index}: native trace / fixed particle0')
    fig.suptitle(f"{record['method']} — {record['task']} — frozen step20 smoke\n{record['objective']}\nNative heads have different objectives; generic physical MC is a separate figure.",fontsize=9)
    fig.tight_layout(rect=(0,0,1,.93));fig.savefig(output/'native_sampler.png',dpi=140);fig.savefig(output/'native_sampler.pdf');plt.close(fig)


def aggregate(output,records):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=[r for r in records if 'physical_mc' in r]
    for task in sorted({r['task'] for r in rows}):
        selected={r['method']:r for r in rows if r['task']==task}
        fig,axes=plt.subplots(1,3,figsize=(16,6),sharey=True,sharex=True)
        for state,ax in enumerate(axes):
            for index,method in enumerate(METHODS):
                if method not in selected:continue
                m=selected[method]['physical_mc'];mean=m['mean'][state];se=m['mc_standard_error'][state]
                ax.plot([mean,m['upper_bound_mean'][state]],[index,index],color='C1',lw=5,alpha=.4)
                ax.errorbar(mean,index,xerr=se,fmt='o',color='C0',capsize=3)
            ax.set(xlabel='Unregularized sparse discounted return',title=f'Valid stage{state+1} junction')
            ax.set_yticks(range(len(METHODS)),METHODS);ax.set_ylim(len(METHODS)-.5,-.5);ax.grid(alpha=.2)
        budgets={(r['physical_mc']['particles'],r['physical_mc']['horizon']) for r in selected.values()}
        fig.suptitle(f'Frozen step20 policies: actual physical continuation; (particles, horizon)={sorted(budgets)}\nBlue: observed return ± MC SE; orange: mean pathwise censored-tail bound, not a confidence interval.\nOne training seed; no native-head calibration.',fontsize=10)
        fig.tight_layout();fig.savefig(output/f'{task}_physical_mc_all13.png',dpi=170);fig.savefig(output/f'{task}_physical_mc_all13.pdf');plt.close(fig)
    write_json(output/'index.json',dict(scientific_status='bounded integration smoke diagnostics',methods=list(METHODS),records=records,
        required_missing=[f'{m}/{t}' for m in METHODS for t in TASKS if not any(r['method']==m and r['task']==t for r in records)],
        physical_mc_methods={task:sorted(r['method'] for r in rows if r['task']==task) for task in {r['task'] for r in rows}},
        total_actual_physical_transitions=sum(r['physical_mc']['actual_transitions'] for r in rows)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--run',type=Path)
    p.add_argument('--roots',type=Path,nargs='+');p.add_argument('--particles',type=int,default=12);p.add_argument('--horizon',type=int,default=500)
    p.add_argument('--mc',action='store_true');p.add_argument('--mc-3d',action='store_true');p.add_argument('--workers',type=int,default=2)
    p.add_argument('--aggregate-only',action='store_true');p.add_argument('--methods',default=','.join(METHODS))
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    if args.run:
        result=collect(args.run,args.output,args.particles,args.horizon,args.mc);print(json.dumps({k:result[k] for k in ('method','task','elapsed_seconds')}));return
    if not args.aggregate_only:
        jobs=[];names=args.methods.split(',')
        for method in names:
            for task in TASKS:
                found=[root/method/task for root in args.roots or [] if (root/method/task/'config.json').exists()]
                if len(found)!=1:raise ValueError(f'Need exactly one frozen run for {method}/{task}: {found}')
                destination=args.output/method/task
                if (destination/'diagnostics.json').exists():
                    saved=json.loads((destination/'diagnostics.json').read_text())
                    expected_mc=task=='complex_maze2d' or task=='navigation3d' and args.mc_3d
                    if saved['checkpoint']['sha256']!=sha(found[0]/'checkpoint.pkl') or saved['config_sha256']!=sha(found[0]/'config.json'):
                        raise ValueError('Refusing to reuse a diagnostic for a different frozen checkpoint/config')
                    frozen_config=json.loads((found[0]/'config.json').read_text())
                    if saved['dataset_sha256']!=sha(frozen_config['dataset']):raise ValueError('Frozen diagnostic dataset file changed')
                    sidecar=Path(frozen_config['dataset']).with_suffix('.json')
                    if saved.get('dataset_metadata_sha256')!=(sha(sidecar) if sidecar.exists() else None):raise ValueError('Frozen diagnostic dataset semantic sidecar changed')
                    if saved['particles']!=args.particles or expected_mc!=('physical_mc' in saved) or expected_mc and saved['physical_mc']['horizon']!=args.horizon:
                        raise ValueError('Existing diagnostic uses a different particle/continuation budget; choose a new output')
                    if sha(destination/'sampler_traces.npz')!=saved['trace_sha256'] or not all((destination/name).exists() for name in ('native_sampler.png','native_sampler.pdf')):
                        raise ValueError('Existing diagnostic artifacts are missing or inconsistent')
                    if expected_mc and sha(destination/'physical_continuations.npz')!=saved['physical_mc']['sha256']:
                        raise ValueError('Existing physical continuation artifact changed')
                    continue
                interpreter='/home/dmsdmswns/miniforge3/envs/'+('doublemdp-torch' if method=='diffusion_ql' else 'doublemdp-jax')+'/bin/python'
                command=[interpreter,'-m',__package__+'.inner','--run',str(found[0]),'--output',str(destination),'--particles',str(args.particles),'--horizon',str(args.horizon)]
                if task=='complex_maze2d' or task=='navigation3d' and args.mc_3d:command.append('--mc')
                jobs.append((method,task,destination,command))
        def run(job):
            method,task,destination,command=job;destination.mkdir(parents=True,exist_ok=True)
            env=dict(os.environ,JAX_PLATFORMS='cpu',CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
            with (destination/'collect.log').open('w') as stream:
                result=subprocess.run(command,env=env,stdout=stream,stderr=subprocess.STDOUT)
            return dict(method=method,task=task,returncode=result.returncode,log=str(destination/'collect.log'))
        failures=[]
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            for result in pool.map(run,jobs):
                print(json.dumps(result),flush=True)
                if result['returncode']:failures.append(result)
        if failures:
            write_json(args.output/'failures.json',failures)
            raise RuntimeError(f'{len(failures)} diagnostic subprocesses failed; inspect failures.json')
    records=[json.loads(path.read_text()) for path in args.output.glob('*/*/diagnostics.json')]
    aggregate(args.output,records)


if __name__=='__main__':main()
