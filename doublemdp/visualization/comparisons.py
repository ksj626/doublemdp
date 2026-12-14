"""Comparative raw learning curves, aligned toy panels and local video galleries."""
from __future__ import annotations
import argparse
from collections import defaultdict
import hashlib
import html
import json
import os
import re
from pathlib import Path
import numpy as np
from ..registry import METHODS,method_spec
from ..logging import write_json

FAMILY_LABELS={
    'simple':'Simple references: BC / IQL Gaussian mean deployment; ReBRAC deterministic actor',
    'diffusion':'Diffusion policies: native samplers and candidate extraction retained',
    'flow':'Flow-trained policies: FQL deploys a one-step student; others retain native flow deployment',
}


def read(path,default=None):
    try:return json.loads(Path(path).read_text())
    except (OSError,ValueError):return default


def _candidate(value):
    return None if value is None else int(value)


def _metric(values):
    return next((key for key in ('normalized_score_mean','success','return_mean') if values.get(key) is not None),None)


def _variant(config):
    return 'qflow_advanced' if config.get('method')=='qflow' and (config.get('source_variant')=='advanced' or config.get('source_profile')=='advanced') else 'canonical'


def _canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)


def _dataset_subset(config):
    from doublemdp.experiments.dataset_size import DEFAULTS
    settings = dict(DEFAULTS, **config.get('dataset_subset', {}))
    return settings if settings['percent'] < 100 else None


def _scientific_config(config):
    """Method settings that must be identical across independent training seeds.

    Seed identifiers, output locations, allocated devices, storage choices and
    the outer iteration budget are intentionally excluded. Budgets and raw data
    are already part of the broad comparison condition.
    """
    ignored={'training_steps','updates','actor_updates','seeds','seed_count','training_seeds','training_seed_values','seed_list_reason'}
    protocol={key:value for key,value in config.get('protocol',{}).items() if key not in ignored}
    payload={key:config.get(key) for key in ('method','agent','entry_point','source_profile','source_variant','source_data_requirements',
        'data_options','dataset_subset','benchmark_protocol','batch_size','rql_sequence_adapter','numerical_variant','sparse','reward')}
    payload['protocol']=protocol
    payload['dataset_subset']=_dataset_subset(config)
    payload['source_commit']=config.get('metadata',{}).get('source_commit')
    payload['evaluation']={key:config.get(key) for key in ('evaluation_seed','eval_episodes','eval_interval','eval_horizon',
        'evaluation_safety_horizon','evaluation_env_options','evaluation_rng_protocol','evaluation_rng_options','vectorized_toy_evaluation','checkpoint_selection')}
    return hashlib.sha256(_canonical(payload).encode()).hexdigest()


def _evaluation_protocol(config,metadata,artifact=None):
    artifact=artifact or {};protocol=config.get('protocol',{})
    seeds=artifact.get('episode_seeds',artifact.get('evaluation_seeds'))
    seed=artifact.get('evaluation_seed',seeds[0] if seeds else config.get('evaluation_seed',protocol.get('evaluation_seed')))
    episodes=artifact.get('episodes',len(seeds) if seeds else config.get('eval_episodes',protocol.get('eval_episodes')))
    result=dict(seed=seed,episodes=episodes,
        horizon=artifact.get('horizon') or config.get('eval_horizon') or config.get('data',{}).get('evaluation_horizon') or metadata.get('evaluation_horizon') or 'environment_default',
        safety_horizon=config.get('evaluation_safety_horizon'),
        reward_preprocessing=metadata.get('reward_preprocessing',protocol.get('reward_preprocessing','saved_rewards')),
        observation_normalization=metadata.get('observation_normalization',protocol.get('observation_normalization')),
        action_normalization=metadata.get('action_normalization',protocol.get('action_normalization')),
        environment_options=config.get('evaluation_env_options',{}))
    # Use observed dataset/runtime evidence, never infer an installed release
    # from a requested config or from a task-name substring.
    benchmark=metadata.get('benchmark')
    if benchmark is None and metadata.get('kind') in ('ogbench','d4rl','robomimic'):benchmark=metadata['kind']
    runtime=artifact.get('runtime',metadata.get('runtime'))
    runtime=runtime if isinstance(runtime,dict) else {}
    versions=runtime.get('versions',runtime)
    runtime_keys=('ogbench','mujoco','mujoco-py','gym','gymnasium','robomimic','robosuite','pybullet','flow','carla','dm-control')
    result['benchmark_identity']=dict(benchmark=benchmark,dataset_release=metadata.get('version',metadata.get('release')),
        source_commit=metadata.get('source_commit'),dataset_reward_timing=metadata.get('reward_timing'),
        evaluation_reward_timing=artifact.get('evaluation_reward_timing',metadata.get('evaluation_reward_timing')),
        runtime_versions={key:versions[key] for key in runtime_keys if isinstance(versions,dict) and key in versions})
    if seeds and seeds!=[int(seeds[0])+i for i in range(len(seeds))]:result['episode_seeds']=seeds
    rng_protocol=artifact.get('evaluation_rng_protocol',config.get('evaluation_rng_protocol'))
    if rng_protocol=='isolated_all_domains_v2':
        result['rng_protocol']=rng_protocol
        result['rng_options']=artifact.get('evaluation_rng_options',config.get('evaluation_rng_options'))
    return result


def _display_name(method,record):
    name=method_spec(method)['metadata']['display_name']
    if _variant(record['config'])=='qflow_advanced':name+=' (advanced variant)'
    if record.get('candidate_count') is not None:name+=f" (candidates={record['candidate_count']})"
    return name


def _videos(directory):
    found=[]
    for movie in sorted(directory.glob('*.mp4')):
        sidecar=movie.with_suffix('.json');item=read(sidecar)
        if item:found.append(dict(sidecar=str(sidecar),path=str(movie),metadata=item))
    return found


def collect(roots):
    """Keep candidate conditions separate and honor recorded source selection.

    Raw checkpoints are learning-curve observations, never additional seeds.
    Native completion and reported scores require SelectionTracker evidence.
    """
    records=[]
    for root in roots:
        for path in sorted(Path(root).rglob('config.json')):
            config=read(path,{})
            if config.get('method') not in METHODS:continue
            directory=path.parent;rows=[];observed_steps=[]
            for state in (read(directory/'status.json',{}),read(directory/'run.json',{})):
                observed_steps.extend(int(state[key]) for key in ('step','updates') if state.get(key) is not None)
            if (directory/'metrics.jsonl').exists():
                for line in (directory/'metrics.jsonl').read_text().splitlines():
                    row=json.loads(line)
                    if row.get('step') is not None:observed_steps.append(int(row['step']))
                    if row.get('phase')=='evaluation':rows.append(row)
            if not rows:
                evaluation=read(directory/'evaluation.json')
                if evaluation:
                    rows=[dict(step=config.get('updates',config.get('steps')),normalized_score_mean=evaluation.get('mean_normalized_score'),
                               return_mean=evaluation.get('mean_return'),evaluation_episodes=evaluation.get('episodes'))]
            native=config.get('profile')=='native_reproduction'
            evaluation_directories=[(directory/'evaluation',None)]
            evaluation_directories.extend((candidate/'evaluation',int(candidate.name.removeprefix('candidate_')))
                for candidate in sorted((directory/'selection').glob('candidate_*')) if candidate.name.removeprefix('candidate_').isdigit())
            for evaluation_directory,count in evaluation_directories:
                for artifact_path in sorted(evaluation_directory.glob('step_*.json')):
                    if not re.fullmatch(r'step_\d+',artifact_path.stem):continue
                    artifact=read(artifact_path,{})
                    if not artifact.get('metrics'):continue
                    step=int(artifact['step'])
                    existing=next((row for row in rows if int(row['step'])==step and _candidate(row.get('evaluation_candidate_count'))==count),None)
                    if existing is None:
                        existing=dict(step=step,phase='evaluation',evaluation_candidate_count=count)
                        rows.append(existing)
                    elif native:continue  # Recorded native selection remains authoritative.
                    else:
                        # The current structured record replaces obsolete metric
                        # keys too (e.g. an old invented success=0 on a bandit).
                        # Keep a log timestamp only for an identical evaluation.
                        changed=any(existing.get(key)!=value for key,value in artifact['metrics'].items())
                        keep={key:existing[key] for key in ('step','phase','evaluation_candidate_count','time') if key in existing and (key!='time' or not changed)}
                        existing.clear();existing.update(keep)
                    existing.update(artifact['metrics'],evaluation_episodes=artifact.get('episodes'),evaluation_artifact=str(artifact_path))
            protocol=read(directory/'protocol_evaluation.json',{})
            protocol_valid=(bool(protocol.get('complete'))
                and protocol.get('requested_budget')==config.get('steps',config.get('updates'))
                and bool(observed_steps) and protocol.get('completed_steps')==max(observed_steps))
            aggregates={_candidate(row.get('candidate_count')):row for row in protocol.get('aggregates',[])}
            by_count=defaultdict(list)
            for row in rows:by_count[_candidate(row.get('evaluation_candidate_count'))].append(row)
            for row in protocol.get('selected_evaluations',[]):
                count=_candidate(row.get('candidate_count'))
                if not any(int(existing['step'])==int(row['step']) for existing in by_count[count]):
                    by_count[count].append(dict(step=int(row['step']),**row['metrics']))
            metadata=read(directory/'dataset.json',{})
            task=config.get('env',config.get('task','unknown'))
            data=config.get('data',{})
            raw_identity=metadata.get('sha256') or metadata.get('file_sha256') or metadata.get('manifest_sha256') or metadata.get('source',{}).get('sha256') or metadata.get('raw_sha256') or metadata.get('source_sha256') or str(config.get('dataset','unspecified'))
            identity=(task,config.get('profile','unspecified'),data.get('modality','state'),raw_identity,
                      config.get('reward','sparse'),config.get('steps',config.get('updates')),
                      config.get('diagnostic_architecture'),config.get('comparison_id'))
            if _dataset_subset(config) is not None:
                identity += (_canonical(_dataset_subset(config)),)
            scientific_digest=_scientific_config(config)
            for count,candidate_rows in by_count.items():
                # Evaluation replay after interruption is one observation per
                # run/step/candidate, not an additional independent seed.
                candidate_rows=sorted({int(row['step']):row for row in candidate_rows}.values(),key=lambda row:row['step'])
                if not candidate_rows:continue
                latest=candidate_rows[-1];aggregate=aggregates.get(count)
                valid_selection=native and protocol_valid and aggregate is not None
                final_metrics=aggregate['metrics'] if valid_selection else latest
                metric=_metric(final_metrics)
                if metric is None:continue
                selected_steps=[int(step) for step in aggregate.get('checkpoint_steps',[])] if valid_selection else [int(latest['step'])]
                # An aggregate has no single policy. Show the final member of
                # its prespecified checkpoint set and label that step explicitly.
                representative_step=max(selected_steps) if selected_steps else int(latest['step'])
                evaluation_directory=directory/'evaluation' if count is None else directory/'selection'/f'candidate_{count}'/'evaluation'
                # A post-training CLI evaluation may declare a different held-out
                # seed/episode count without changing the frozen training config.
                # Native selection uses its recorded author protocol instead.
                actual_evaluation=read(evaluation_directory/f'step_{representative_step:09d}.json',{}) if not native else {}
                videos=_videos(evaluation_directory)
                legacy_video=read(directory/'video.json') if count is None else None
                if not native and not actual_evaluation:
                    # Legacy pilots saved their protocol alongside evaluation,
                    # rather than in the training config. A selected video can
                    # establish its first seed/horizon, never an episode count.
                    actual_evaluation={key:legacy_video[key] for key in ('evaluation_seed','horizon') if legacy_video and key in legacy_video}
                    actual_evaluation.update(read(directory/'evaluation.json',{}))
                evaluation_protocol=_evaluation_protocol(config,metadata,actual_evaluation)
                if legacy_video:
                    location=Path(legacy_video.get('path',legacy_video.get('video',directory/'video.mp4')))
                    if location.exists():videos.append(dict(sidecar=str(directory/'video.json'),path=str(location),metadata=legacy_video))
                trajectory=evaluation_directory/f'step_{representative_step:09d}.trajectories.npz'
                complete=bool(valid_selection) if native else int(latest['step'])>=config.get('steps',config.get('updates',latest['step']))
                records.append(dict(directory=str(directory),method=config['method'],seed=config.get('seed',0),config=config,
                    candidate_count=count,final_budget_reached=complete,protocol_complete=protocol_valid,
                    selection_rule=protocol.get('checkpoint_rule') if native else 'final_requested_budget',
                    selected_checkpoint_steps=selected_steps,representative_checkpoint_step=representative_step,
                    dataset=metadata,group=identity+(_canonical(evaluation_protocol),_variant(config),count),
                    scientific_config_sha256=scientific_digest,evaluation_protocol=evaluation_protocol,
                    rows=candidate_rows,metric=metric,final_value=final_metrics[metric],
                    final_metrics=final_metrics,videos=videos,trajectory=str(trajectory) if trajectory.exists() else None))
    return records


def _independent_runs(records,method):
    # A repeated run/evaluation of one training seed is not independent.
    matching=[row for row in records if row['method']==method]
    if len({row['group'] for row in matching})>1:
        raise ValueError(f'{method}: different comparison/evaluation/candidate conditions must be plotted separately')
    digests={row['scientific_config_sha256'] for row in matching}
    if len(digests)>1:
        variants={digest:[row['directory'] for row in matching if row['scientific_config_sha256']==digest] for digest in sorted(digests)}
        raise ValueError(f'{method}: multiple scientific configurations cannot be pooled as independent seeds. Use distinct comparison_id values for deliberate variants, or provide only one locked configuration. Variants: {variants}')
    unique={}
    for row in matching:
        if row['seed'] in unique and row['directory']!=unique[row['seed']]['directory']:
            raise ValueError(f'{method}: duplicate training seed {row["seed"]} has multiple run directories; supply a preregistered resolution instead of choosing a rerun')
        unique[row['seed']]=row
    return list(unique.values())


def selected(records):
    chosen={}
    for method in METHODS:
        rows=sorted(_independent_runs([r for r in records if r['final_budget_reached']],method),key=lambda r:(r['final_value'],r['seed']))
        if rows:chosen[method]=rows[len(rows)//2]
    return chosen


def curves(records,destination,*,stem='learning_curves',family=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    metric=records[0]['metric'];fig,axes=plt.subplots(1,2,figsize=(13,5))
    inputs=[]
    for index,method in enumerate(METHODS):
        runs=_independent_runs(records,method)
        if not runs:continue
        by_step=defaultdict(list)
        for run in runs:
            first_time=next((row['time'] for row in run['rows'] if row.get('time') is not None),None)
            for row in run['rows']:
                if row.get(metric) is None:continue
                by_step[row['step']].append(row[metric]);inputs.append(dict(method=method,seed=run['seed'],**row))
            timed=[row for row in run['rows'] if row.get('time') is not None and row.get(metric) is not None]
            if first_time is not None and len(timed)>1:
                # Runtime origin is read from first training log, never assumed
                # equal to the first evaluation timestamp.
                log=Path(run['directory'])/'metrics.jsonl';origin=json.loads(log.read_text().splitlines()[0])['time']
                axes[1].plot([(row['time']-origin)/3600 for row in timed],[row[metric] for row in timed],color=f'C{index%10}',alpha=.45,marker='.')
        xs=sorted(by_step);means=np.array([np.mean(by_step[x]) for x in xs]);ns=np.array([len(by_step[x]) for x in xs])
        se=np.array([np.std(by_step[x],ddof=1)/np.sqrt(len(by_step[x])) if len(by_step[x])>1 else np.nan for x in xs])
        axes[0].plot(xs,means,label=f"{_display_name(method,runs[0])} (n={len(runs)})",marker='.',color=f'C{index%10}')
        axes[0].fill_between(xs,means-se,means+se,color=f'C{index%10}',alpha=.15)
    axes[0].set(xlabel='Outer optimizer iterations (component counts in raw logs)',ylabel=metric)
    axes[1].set(xlabel='Elapsed hours since first logged update',ylabel=metric)
    axes[0].legend(fontsize=7,ncol=2);axes[0].grid(alpha=.2);axes[1].grid(alpha=.2)
    evaluation=records[0]['evaluation_protocol']
    title='Raw checkpoints; mean ± training-seed SE where n > 1; no smoothing' if family is None else FAMILY_LABELS[family]
    fig.suptitle(f"{title}\nEvaluation: {evaluation['episodes']} episodes, seed {evaluation['seed']}, horizon {evaluation['horizon']}\nSingle-checkpoint pilots do not establish a learning curve or reproduction")
    fig.tight_layout();fig.savefig(destination/f'{stem}.png',dpi=160);plt.close(fig)
    write_json(destination/('curve_inputs.json' if stem=='learning_curves' else stem+'_inputs.json'),inputs)


def toy_panels(records,destination,*,methods=METHODS,stem='all_methods',family=None):
    from ..toys import make_toy
    import matplotlib.pyplot as plt
    picks={method:row for method,row in selected(records).items() if method in methods}
    if not picks:return
    first=next(iter(picks.values()));kind=first['config'].get('env')
    if kind not in ('bandit3d','complex_maze2d','navigation3d'):return
    metadata=first['dataset'];dimension=3 if kind in ('bandit3d','navigation3d') else 2
    env=make_toy(kind,stages=metadata.get('stages',3),gap=metadata.get('gap',False))
    def geometry(ax):
        if kind=='bandit3d':
            ax.scatter(*env.centers.T,c='gray',alpha=.2,s=150)
            ax.set(xlim=(-1,1),ylim=(-1,1),zlim=(-1,1));ax.set_box_aspect((1,1,1))
        elif dimension==2:
            from matplotlib.patches import Rectangle
            ax.set_facecolor('#929da6')
            for low,high in env.boxes:ax.add_patch(Rectangle(low,*(high-low),facecolor='#e7eef2',edgecolor='none'))
            ax.set(xlim=env.bounds[:,0],ylim=env.bounds[:,1],aspect='equal')
        else:
            from itertools import product
            from mpl_toolkits.mplot3d.art3d import Line3DCollection
            edges=[]
            for low,high in env.boxes:
                corners=np.asarray(list(product(*zip(low,high))))
                edges.extend(np.stack([a,b]) for i,a in enumerate(corners) for b in corners[i+1:] if np.count_nonzero(a!=b)==1)
            ax.add_collection3d(Line3DCollection(edges,colors='#8ba2b1',alpha=.27,linewidths=.5))
            ax.set(xlim=env.bounds[:,0],ylim=env.bounds[:,1],zlim=env.bounds[:,2]);ax.set_box_aspect(env.bounds[1]-env.bounds[0])
        if kind!='bandit3d':
            ax.scatter(*env.start,c='green',s=20,zorder=5);ax.scatter(*env.goal,c='red',s=25,zorder=5)
        if dimension==3:ax.view_init(elev=25,azim=-58)
        ax.tick_params(labelsize=6)

    columns=4 if family is None else 3;rows=int(np.ceil((len(methods)+3)/columns))
    fig=plt.figure(figsize=(16,10) if dimension==2 and family is None else (16,12) if kind=='navigation3d' and family is None else (16,16) if family is None else (14,rows*(2.7 if dimension==2 else 3.5 if kind=='navigation3d' else 4.2)));raw={}
    for i,method in enumerate(methods):
        ax=fig.add_subplot(rows,columns,i+1,projection='3d' if dimension==3 else None)
        record=picks.get(method);title=_display_name(method,record) if record else method_spec(method)['metadata']['display_name']
        geometry(ax)
        if record and record['trajectory']:
            with np.load(record['trajectory'],allow_pickle=False) as data:
                if kind=='bandit3d':
                    points=data['executed_actions'];ax.scatter(*points.T,s=6,alpha=.5)
                else:
                    points=data['physical_0'] if 'physical_0' in data else data['positions'][data['episode_ids']==0]
                    ax.plot(*points.T,lw=2,zorder=6)
                raw[method]=points.copy()
            ax.set_title(f"{title}\nseed {record['seed']}, {record['metric']}={record['final_value']:.3g}\npolicy step {record['representative_checkpoint_step']}",fontsize=9)
        else:ax.set_title(title+'\nPending execution' if record is None else title+'\nTrajectory unavailable',fontsize=9)
        ax.tick_params(labelsize=6)
    ax=fig.add_subplot(rows,columns,len(methods)+1);available=[m for m in methods if m in picks]
    values=[picks[m]['final_value'] for m in available]
    ax.barh(range(len(available)),values);ax.scatter(values,range(len(available)),s=15,color='#234e70',zorder=4,clip_on=False)
    ax.set_yticks(range(len(available)),available,fontsize=7);ax.set_xlabel(first['metric'])
    if first['metric']=='success':ax.set_xlim(0,1)
    ax=fig.add_subplot(rows,columns,len(methods)+2);ax.axis('off');ax.text(0,1,'Selection: median reported training seed\namong currently available runs;\nnative scores use recorded selection;\nfirst fixed held-out episode.\nPending panels are not zero scores.\nIdentical camera and axes.\nSmoke budgets are not final results.',va='top',fontsize=10)
    ax=fig.add_subplot(rows,columns,len(methods)+3,projection='3d' if dimension==3 else None);geometry(ax)
    reference=None;reference_path=None
    candidates=[Path(first['config']['planning_reference'])] if first['config'].get('planning_reference') else []
    candidates.extend(parent/'figures/toy_design/planning_reference.json' for parent in Path(destination).resolve().parents)
    for candidate in candidates:
        row=read(candidate,{}).get(str(dimension),{})
        if kind!='bandit3d' and row.get('map_id')==env.map_id:
            reference,reference_path=row,candidate;break
    if reference and reference.get('plans'):
        plan=reference['plans'][-1];points=np.asarray(plan['points']);ax.plot(*points.T,color='#bd7813',lw=1.8,zorder=6);raw['reference_geometric_plan']=points
        controller=reference.get('refined_plan_controller',reference.get('controller',{}));means=controller.get('mean',{})
        title='Geometric plan; evaluation-only reference'
        if 'success' in means and 'steps' in means:title+=f"\ncontroller success={means['success']:.3g}; steps={means['steps']:.3g}\n{controller['episodes']} episodes, seed {controller['evaluation_seed']}"
        ax.set_title(title,fontsize=8)
        write_json(destination/'controller_reference.json',dict(source=str(reference_path),sha256=hashlib.sha256(reference_path.read_bytes()).hexdigest(),map_id=env.map_id,plan=plan,controller={key:value for key,value in controller.items() if key!='episodes_data'},interpretation='line is the saved geometric plan, not a learned-policy rollout or exact continuous optimum'))
    else:ax.set_title('Exact free-space geometry\nNo matching measured controller artifact' if kind!='bandit3d' else 'Bandit support-mode centers\nGeometry reference; no learned score',fontsize=9)
    evaluation=first['evaluation_protocol']
    title=f'{kind}: {first["config"].get("profile")} — {len(picks)}/{len(methods)} executed methods'
    if family:title+='\n'+FAMILY_LABELS[family]
    fig.suptitle(f'{title}\nEvaluation: {evaluation["episodes"]} episodes, seed {evaluation["seed"]}, horizon {evaluation["horizon"]}',fontsize=13)
    fig.tight_layout(rect=(0,0,.975,.95) if dimension==3 else (0,0,1,1));fig.savefig(destination/f'{stem}.png',dpi=150);plt.close(fig)
    np.savez_compressed(destination/('panel_inputs.npz' if stem=='all_methods' else stem+'_inputs.npz'),**raw)


def family_companions(records,destination):
    result={}
    for family in FAMILY_LABELS:
        methods=tuple(method for method in METHODS if method_spec(method)['metadata']['display_family']==family)
        subset=[record for record in records if record['method'] in methods]
        if not subset:continue
        stem=f'family_{family}'
        curves(subset,destination,stem=stem+'_curves',family=family)
        toy_panels(subset,destination,methods=methods,stem=stem,family=family)
        result[family]=dict(label=FAMILY_LABELS[family],methods=list(methods),executed_methods=sorted({row['method'] for row in subset}),
            actors={method:{key:method_spec(method)['metadata'][key] for key in ('training_parameterization','deployment_parameterization')} for method in methods},
            files=[path.name for path in sorted(destination.glob(stem+'*')) if path.is_file()])
    write_json(destination/'family_companions.json',result)
    return result


def synchronized_video(records,destination):
    import imageio.v2 as imageio
    from PIL import Image,ImageDraw
    picks=selected(records);sources={};readers={};last={};fps=20;stride=2
    for method,run in picks.items():
        videos=[v for v in run['videos'] if v['metadata'].get('selected_episode',0)==0 and int(v['metadata'].get('step',run['representative_checkpoint_step']))==run['representative_checkpoint_step']]
        if videos:
            sources[method]=videos[-1]
    if not sources:return None
    path=destination/'synchronized.mp4'
    fingerprint=hashlib.sha256(json.dumps(dict(
        sources={method:dict(path=video['path'],metadata=video['metadata'],
            sha256=hashlib.sha256(Path(video['path']).read_bytes()).hexdigest(),
            final_value=picks[method]['final_value'],checkpoint_step=picks[method]['representative_checkpoint_step']) for method,video in sources.items()},
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),fps=fps,stride=stride),sort_keys=True).encode()).hexdigest()
    previous=read(path.with_suffix('.json'),{})
    if path.exists() and previous.get('input_fingerprint')==fingerprint and previous.get('sha256')==hashlib.sha256(path.read_bytes()).hexdigest():return path
    readers={method:imageio.get_reader(video['path']) for method,video in sources.items()}
    # Match physical environment steps, independent of denoising/flow NFE.
    def selected_length(video):
        metadata=video['metadata'];episode=metadata.get('selected_episode',0)
        if metadata.get('lengths'):return int(metadata['lengths'][episode])
        return int(metadata.get('horizon',metadata.get('selected_length',500)))
    horizons=[selected_length(video) for video in sources.values()]
    horizon=max(horizons);width,height=256,224
    cursors={method:-1 for method in readers};exhausted=set()
    try:
        with imageio.get_writer(path,fps=fps,codec='libx264',quality=6) as writer:
            for step in sorted(set([*range(0,horizon+1,stride),horizon])):
                canvas=Image.new('RGB',(4*width,4*height),'white');draw=ImageDraw.Draw(canvas)
                for index,method in enumerate(METHODS):
                    x=(index%4)*width;y=(index//4)*height
                    draw.text((x+5,y+4),method,fill='black')
                    if method not in readers:draw.text((x+5,y+40),'Pending execution',fill='gray');continue
                    metadata=sources[method]['metadata'];source_stride=metadata.get('stride',metadata.get('render_every_environment_steps',1))
                    target=step//source_stride
                    while cursors[method]<target and method not in exhausted:
                        try:last[method]=readers[method].get_next_data();cursors[method]+=1
                        except (IndexError,StopIteration):exhausted.add(method)
                    if method in last:canvas.paste(Image.fromarray(last[method]).resize((width,height-28)),(x,y+24))
                draw.text((width+5,3*height+10),f'Environment step {step}\nHold final frame after termination\nGenerative NFE differs by method',fill='black')
                writer.append_data(np.asarray(canvas))
    finally:
        for reader in readers.values():reader.close()
    manifest=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),input_fingerprint=fingerprint,fps=fps,environment_step_stride=stride,
                  selection='median protocol-selected score among currently available training seeds; final prespecified selected checkpoint for aggregate protocols; first fixed held-out episode; provisional until required seeds complete',
                  synchronization='shared environment step; hold final frame after episode end; inner-generation times are not synchronized',sources=sources)
    write_json(path.with_suffix('.json'),manifest);return path


def related_artifacts(output):
    """Link shared diagnostics/exports in place; never copy stale result tables."""
    expansion=output.parent;diagnostics=expansion/'inner_diagnostics20';items=[];atlases=[];exports=[]
    def link(path,label):
        path=Path(path)
        if not path.exists():return ''
        href=os.path.relpath(path,output)
        items.append(dict(path=str(path),label=label,href=href))
        return f'<a href="{html.escape(href)}">{html.escape(label)}</a>'
    primary=[]
    for filename,label in [('index.json','Frozen step20 diagnostic index'),
        ('complex_maze2d_physical_mc_all13.png','All13 physical continuation MC (PNG)'),
        ('complex_maze2d_physical_mc_all13.pdf','All13 physical continuation MC (PDF)'),
        ('dataset_identity_audit.json','Frozen dataset / checkpoint identity audit')]:
        entry=link(diagnostics/filename,label)
        if entry:primary.append(entry)
    groups=defaultdict(list)
    for record in read(diagnostics/'index.json',{}).get('records',[]):
        directory=diagnostics/record['method']/record['task'];links=[]
        for filename,label in [('native_sampler.png','atlas PNG'),('native_sampler.pdf','atlas PDF'),('diagnostics.json','metadata'),
            ('sampler_traces.npz','native numeric traces'),('physical_continuations.npz','physical continuation samples')]:
            entry=link(directory/filename,label)
            if entry:links.append(entry)
        if links:
            groups[record['task']].append(f'<li>{html.escape(record["method"])}: '+', '.join(links)+'</li>')
            atlases.append(dict(method=record['method'],task=record['task'],checkpoint_step=record['checkpoint_step'],directory=str(directory)))
    export_links=[]
    for filename in ('export_summary.json','results.csv','coverage.csv','videos.csv','task_hyperparameters.csv','hyperparameter_provenance.csv','resolved_configs.jsonl'):
        path=expansion/'exports'/filename;entry=link(path,filename)
        if entry:export_links.append(entry);exports.append(str(path))
    sections=''
    if primary or groups:
        sections+='<h2>Fixed step20 expanded-MDP diagnostics</h2><p>Bounded integration evidence from frozen checkpoints. Physical MC and native objective-specific heads are separate; these are not full-budget results.</p><p>'+ ' · '.join(primary)+'</p>'
        sections+=''.join(f'<h3>{html.escape(task)}</h3><ul>'+''.join(links)+'</ul>' for task,links in sorted(groups.items()))
    if export_links:sections+='<h2>Coverage, results, and hyperparameters</h2><p>Current export files are linked directly; blocked and pending rows remain visible.</p><ul>'+''.join('<li>'+entry+'</li>' for entry in export_links)+'</ul>'
    historical=expansion/'historical_policy_videos';historical_links=[]
    for filename,label in [('index.html','Selected historical RQL policy videos'),('manifest.json','Video-only recording status and interactions'),('audit.json','Frozen four-seed selection audit'),('verification.json','Saved checkpoint/video verification')]:
        entry=link(historical/filename,label)
        if entry:historical_links.append(entry)
    if historical_links:sections+='<h2>Historical RQL video-only evidence</h2><p>Selected final-checkpoint policies from the earlier forty task conditions. New single-rollout observations and bounded failure searches never replace the saved fifty-episode quantitative scores. Historical training source snapshots are unavailable; recording provenance and remaining failure-video gaps are explicit in the manifest.</p><p>'+' · '.join(historical_links)+'</p>'
    counts=dict(linked_method_task_atlases=len(atlases),linked_exports=len(exports))
    historical_manifest=read(historical/'manifest.json',{});verified=read(historical/'verification.json',{})
    if historical_manifest:
        counts.update(historical_conditions=historical_manifest.get('completed'),historical_videos=verified.get('selected_policy_videos'),
            missing_failure_video_conditions=historical_manifest.get('missing_required_failure_video',[]))
    execution_links=[]
    for filename,label in [('full_jobs.json','Exact full-budget anchor jobs'),('flow_pilot_gates.json','Measured flow/RQL GPU calibration gates'),
        ('supervisor/launch.json','Worker checkout and GPU admission policy'),('supervisor/supervisor.json','Observed hardware admission and execution status'),
        ('supervisor/queue_status.json','Queue and recorded resume environments'),('supervisor/resource_admissions.jsonl','Observed shared-GPU admission snapshots')]:
        entry=link(expansion/'anchor_execution'/filename,label)
        if entry:execution_links.append(entry)
    if execution_links:
        sections+='<h2>Full-budget anchor execution</h2><p>Queued or running anchors are unfinished experiments. Worker checkout and environment are recorded separately from scientific configuration. Shared-GPU wall time includes uncontrolled concurrent workloads; calibration timing is conditional on its recorded hardware.</p><p>'+' · '.join(execution_links)+'</p>'
        counts['linked_execution_manifests']=len(execution_links)
    preflight=link(expansion/'anchor_plans/bdpo_source_loop_halfcheetah/gpu_preflight.json','Planned BDPO source-loop GPU preflight and required source XLA flags')
    if preflight:sections+='<p>'+preflight+'. This plan does not establish execution or flags for existing anchor jobs.</p>'
    write_json(output/'related_artifacts.json',dict(artifacts=items,atlases=atlases,exports=exports))
    return sections,counts


def build(roots,output,movies=False):
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True);groups=defaultdict(list)
    for record in collect(roots):groups[record['group']].append(record)
    # Validate every condition before writing any new plot or choosing a median.
    for records in groups.values():
        for method in {record['method'] for record in records}:_independent_runs(records,method)
    links=[];manifest=[]
    for identity,records in groups.items():
        token=hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:12];destination=output/token;destination.mkdir(exist_ok=True)
        curves(records,destination);toy_panels(records,destination);families=family_companions(records,destination)
        movie=synchronized_video(records,destination) if movies else None
        payload=dict(condition=identity,run_directories=[r['directory'] for r in records],executed_methods=sorted(set(r['method'] for r in records)),required_methods=list(METHODS),
                     directory=str(destination),family_companions=families,
                     evaluation_protocol=records[0]['evaluation_protocol'],comparison_id=records[0]['config'].get('comparison_id'),scientific_config_sha256={record['method']:record['scientific_config_sha256'] for record in records},
                     selection='provisional median protocol-selected training seed among available runs; raw checkpoints shown separately',representative_checkpoints={method:run['representative_checkpoint_step'] for method,run in selected(records).items()},candidate_count=identity[-1],smoothing='none',uncertainty='SE across independent training seeds; unavailable at n=1')
        write_json(destination/'manifest.json',payload);manifest.append(payload)
        condition_label=[*identity[:3]]
        evaluation=records[0]['evaluation_protocol']
        condition_label.append(f"eval n={evaluation['episodes']}, seed={evaluation['seed']}, horizon={evaluation['horizon']}")
        benchmark=evaluation['benchmark_identity']
        if benchmark['benchmark']:
            condition_label.append(f"benchmark={benchmark['benchmark']}, dataset release={benchmark['dataset_release'] or 'unknown'}, eval reward timing={benchmark['evaluation_reward_timing'] or 'unknown'}")
        if evaluation.get('rng_protocol'):condition_label.append('RNG='+evaluation['rng_protocol'])
        if records[0]['config'].get('comparison_id'):condition_label.append(f"comparison={records[0]['config']['comparison_id']}")
        subset=_dataset_subset(records[0]['config'])
        if subset:
            condition_label.append(f"dataset={subset['percent']}% trajectories, {subset['strategy']}, subset seed={subset['seed'] if subset['seed'] is not None else 'training seed'}")
        if identity[-2]!='canonical':condition_label.append(identity[-2])
        if identity[-1] is not None:condition_label.append(f'candidates={identity[-1]}')
        title=html.escape(' | '.join(map(str,condition_label)));items=[]
        for filename in ('all_methods.png','learning_curves.png','synchronized.mp4','manifest.json','curve_inputs.json'):
            if (destination/filename).exists():items.append(f'<a href="{filename}">{filename}</a>')
        for family,companion in families.items():
            for filename in companion['files']:
                if filename.endswith('.png'):items.append(f'<a href="{filename}">{html.escape(companion["label"])} — {filename}</a>')
        items.append('<a href="family_companions.json">Family actor definitions and raw figure inputs</a>')
        for record in records:
            for video in record['videos']:
                relative=Path(__import__('os').path.relpath(video['path'],destination))
                items.append(f'<a href="{html.escape(str(relative))}">{record["method"]} seed {record["seed"]} video</a>')
        (destination/'index.html').write_text(f'<!doctype html><meta charset="utf-8"><title>{title}</title><h1>{title}</h1><p>Actual runs: {len(records)}. Completion and reproduction remain separate.</p><ul>'+''.join(f'<li>{item}</li>' for item in items)+'</ul>')
        links.append(f'<li><a href="{token}/index.html">{title}</a> ({len(payload["executed_methods"])}/13 methods)</li>')
    write_json(output/'manifest.json',manifest)
    related,related_counts=related_artifacts(output)
    summary=dict(condition_groups=len(manifest),unique_runs=len({path for row in manifest for path in row['run_directories']}),
        all13_conditions=sum(len(row['executed_methods'])==13 for row in manifest),
        synchronized_comparisons=sum((Path(row['directory'])/'synchronized.mp4').exists() for row in manifest),
        family_groups=sum(len(row['family_companions']) for row in manifest),
        family_toy_panels=sum((Path(row['directory'])/f'family_{family}.png').exists() for row in manifest for family in row['family_companions']),
        scientific_status='bounded smoke and integration evidence; no full benchmark matrix reproduction',**related_counts)
    write_json(output/'gallery_summary.json',summary)
    (output/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Offline comparisons</title><h1>Offline comparisons</h1><p>Figures use actual logged checkpoints. Missing methods remain pending; pilot results are not paper reproductions.</p><p><a href="gallery_summary.json">Gallery counts</a> · <a href="manifest.json">Exact comparison conditions</a></p><ul>'+''.join(links)+'</ul>'+related)
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--runs',type=Path,nargs='+',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--movies',action='store_true')
    args=p.parse_args();print(build(args.runs,args.output,args.movies))


if __name__=='__main__':main()
