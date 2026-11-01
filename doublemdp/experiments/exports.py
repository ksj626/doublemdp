"""Provisional benchmark/configuration/results/video CSVs from actual evidence.

No simulator, model or pickle is loaded. Planned references never become result
rows. CSV cells use deterministic JSON for compound values and blanks for nulls.
"""
from collections import Counter,defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
from copy import deepcopy as deepcopy_config
from .configuration import canonical,config_hash,condition_hash,condition_configuration,flatten,read_json,resolve_config,method_definition
from doublemdp.registry import METHODS
from doublemdp.benchmarks.inventory import inventory


def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def cell(value):
    if value is None:return ''
    if isinstance(value,(dict,list,tuple,bool)):return canonical(value)
    if isinstance(value,float) and not math.isfinite(value):return ''
    return str(value)


def write_csv(path,rows,key):
    """Validate uniqueness and exact CSV string round trip before publication."""
    path=Path(path);rows=list(rows);seen=set()
    for row in rows:
        identity=tuple(cell(row.get(k)) for k in key)
        if identity in seen:raise ValueError(f'Duplicate {path.name} key: {identity}')
        seen.add(identity)
    fields=sorted(set().union(*(r.keys() for r in rows))) if rows else list(key)
    temporary=path.with_suffix('.tmp')
    with temporary.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for row in rows:writer.writerow({k:cell(v) for k,v in row.items()})
    with temporary.open(newline='') as stream:
        for actual,expected in zip(csv.DictReader(stream),rows):
            if actual!={k:cell(expected.get(k)) for k in fields}:raise AssertionError('CSV round-trip mismatch')
    os.replace(temporary,path)
    return dict(rows=len(rows),sha256=file_hash(path))


def _last_jsonl(path):
    if not path.exists():return {}
    with path.open('rb') as stream:
        stream.seek(max(0,path.stat().st_size-131072));lines=stream.read().splitlines()
    for line in reversed(lines):
        try:return json.loads(line)
        except (json.JSONDecodeError,UnicodeDecodeError):continue
    return {}


def _live(pid):
    try:return 'doublemdp' in Path(f'/proc/{int(pid)}/cmdline').read_text()
    except (OSError,TypeError,ValueError):return False


def _task_lookup(rows,name):
    if isinstance(name,dict):name=name.get('id',name.get('environment'))
    for row in rows:
        names={row['id'],row.get('api_name'),*row.get('aliases',[])}
        if row['benchmark']=='d4rl':names.add(row['environment'])
        if name in names or 'ogbench:'+str(name) in names:return row
    return dict(id='toy:'+str(name),benchmark='toy',environment=name,dataset=name,modality='state',release='historical_or_explicit_custom',role='training_dataset',action_space='continuous')


def _evaluation(directory,step):
    def enriched(value,path):
        actual_step=value.get('step',step)
        try:actual_step=int(Path(path).stem.split('_')[-1])
        except (ValueError,TypeError):pass
        detail=read_json(directory/'evaluation'/f'step_{int(actual_step):09d}.json',{}) if actual_step is not None else {}
        return {**detail,**value},str(path)
    for name in ('evaluation.json','original_evaluation.json',f'evaluation_{step}.json','toy_evaluation.json'):
        value=read_json(directory/name)
        if value:return enriched(value,directory/name)
    numbered=[]
    for path in directory.glob('evaluation_*.json'):
        try:numbered.append((int(path.stem.split('_')[-1]),path))
        except ValueError:continue
    eligible=[x for x in numbered if step is None or x[0]<=step]
    if eligible:
        _,path=max(eligible);return enriched(read_json(path),path)
    return {},None


def collect_runs(outputs,rows=None):
    rows=inventory() if rows is None else rows;outputs=Path(outputs);runs=[]
    historical=defaultdict(list)
    for marker in sorted((outputs/'expansion/historical_policy_videos').glob('*/video_only.json')):
        record=read_json(marker,{})
        if record.get('status')!='complete' or record.get('artifact_role')!='video_only_historical' or record.get('quantitative_evaluation') is not False:continue
        selected=record.get('selected',{});original=Path(selected.get('run',''))
        identity=record.get('checkpoint_identity',{})
        protected=((selected.get('config'),selected.get('config_sha256')),(selected.get('metrics'),selected.get('metrics_sha256')),
                   (selected.get('checkpoint'),identity.get('sha256')))
        if not all(path and checksum and Path(path).is_file() and file_hash(path)==checksum for path,checksum in protected):continue
        if not all(Path(path).resolve().parent==original.resolve() for path,_ in protected):continue
        for saved in record.get('videos',[]):
            sidecar=Path(saved['metadata']);video=read_json(sidecar,{})
            if video.get('artifact_role')!='video_only_historical' or video.get('quantitative_evaluation') is not False:continue
            if Path(video.get('original_run','')).resolve()!=original.resolve():continue
            if video.get('checkpoint_sha256')!=identity['sha256'] or video.get('original_final_metrics_sha256')!=selected['metrics_sha256']:continue
            if video.get('config_sha256')!=selected['config_sha256'] or Path(video.get('checkpoint_path','')).resolve()!=Path(selected['checkpoint']).resolve():continue
            if Path(video.get('original_final_metrics','')).resolve()!=Path(selected['metrics']).resolve():continue
            path=Path(video.get('video',''))
            if not path.is_file() or video.get('video_sha256')!=saved.get('video_sha256') or file_hash(path)!=saved['video_sha256']:continue
            historical[str(original.resolve())].append(dict(video,manifest=str(sidecar),path=str(path),video_only_manifest=str(marker)))
    directories=set()
    for root in (outputs/'runs',outputs/'expansion'):
        if root.exists():
            for name in ('config.json','run.json'):directories.update(p.parent for p in root.rglob(name))
    for directory in sorted(directories):
        if (directory/'video_only.json').exists():continue # Recording artifacts never become new training or quantitative evaluation rows.
        run=read_json(directory/'run.json',{});status=read_json(directory/'status.json',{})
        cfg=read_json(directory/'config.json')
        if cfg is None and isinstance(run.get('config'),dict):
            cfg=dict(method=run['config'].get('name'),agent=run['config'],env=run.get('task'),seed=run.get('seed'),profile=run['config'].get('profile'),steps=run['config'].get('pretrain_steps',0)+run['config'].get('train_steps',0),strict_offline=True)
        if not cfg:continue
        method=cfg.get('method')
        if method not in METHODS:continue # Historical removed algorithms never enter the active benchmark.
        if not (run or status or (directory/'metrics.jsonl').exists() or (directory/'checkpoint.pkl').exists()):continue # Configuration files alone are not executed evidence.
        name=cfg.get('env',cfg.get('task',run.get('task')));task=_task_lookup(rows,cfg.get('data',{}).get('id') or name)
        data=read_json(directory/'dataset.json',run.get('dataset',cfg.get('data',{}))) or {}
        last=_last_jsonl(directory/'metrics.jsonl');step=run.get('updates',status.get('step',last.get('step')))
        if last.get('step') is not None and (step is None or last['step']>step):step=last['step']
        if step is None and run.get('completed_pretrain_steps') is not None:step=run.get('completed_pretrain_steps',0)+run.get('completed_train_steps',0)
        state=run.get('status',status.get('status','unknown'))
        if state=='running' and not _live(run.get('pid',status.get('pid'))):state='interrupted_resume_required'
        interruption=read_json(directory/'INTERRUPTION.json')
        if interruption and not _live(run.get('pid',status.get('pid'))) and state in ('unknown','running','interrupted_resume_required','interrupted_pending_gpuallocation'):
            state='interrupted_resume_required'
        ev,ev_path=_evaluation(directory,step);checkpoint=next((p for p in (directory/'checkpoint.pkl',directory/'latest.pt') if p.exists()),None)
        cfg_hash=config_hash(cfg);cid=condition_hash(cfg);method_meta=cfg.get('metadata',cfg.get('source',method_definition(method)['metadata']))
        if not isinstance(method_meta,dict):method_meta=method_definition(method)['metadata']
        counters=run.get('counters',status.get('accounting',{}));invalid=read_json(directory/'SCIENTIFIC_LIMITATIONS.json')
        completed=state in ('complete','complete_integration')
        expected=run.get('configuration_sha256')
        integrity=not expected or not (directory/'config.json').exists() or file_hash(directory/'config.json')==expected
        if not integrity:state='artifact_integrity_failure';completed=False
        audited=read_json(directory/'protocol_evaluation.json',{})
        protocol_valid=audited.get('complete') is True and audited.get('requested_budget')==cfg.get('steps') and audited.get('completed_steps')==step
        policy_aggregates=audited.get('aggregates',[]) if protocol_valid else []
        if len(policy_aggregates)==1:
            ev={**ev,**policy_aggregates[0]['metrics']}
            if audited.get('selected_evaluations'):ev['episodes']=audited['selected_evaluations'][0]['episodes']
        reward=ev.get('mean_return',ev.get('return_mean',ev.get('mean_reward',ev.get('reward_mean'))))
        normalized=ev.get('mean_normalized_score',ev.get('normalized_score_mean'))
        if normalized is None and ev.get('normalized_scores'):normalized=statistics.mean(ev['normalized_scores'])
        success=ev.get('success') if not ev.get('success_metric_reason') else None;metric='d4rl_normalized_score_x100' if normalized is not None else 'success_percent' if success is not None else 'raw_return'
        score=normalized if normalized is not None else float(success)*100 if success is not None else reward
        run_id=hashlib.sha256((str(directory.resolve())+'|'+cfg_hash).encode()).hexdigest()
        videos=[]
        manifests=[directory/'video.json',directory/'video_manifest.json',*sorted((directory/'evaluation').glob('*.json')),*sorted(directory.glob('selection/**/evaluation/*.json'))]
        for manifest in manifests:
            video=read_json(manifest)
            if not video or not any(key in video for key in ('path','video')):continue
            path=Path(video.get('path',video.get('video',directory/'policy.mp4')))
            if not path.is_absolute():path=directory/path
            valid=path.exists() and video.get('demonstration') is not True and video.get('demonstration_playback') is not True
            expected_video_hash=video.get('sha256',video.get('video_sha256'))
            if valid and expected_video_hash:valid=file_hash(path)==expected_video_hash
            if valid:videos.append(dict(video,run_id=run_id,config_id=cfg_hash,manifest=str(manifest),path=str(path)))
        videos=list({v['path']:v for v in videos}.values())
        videos.extend(dict(video,run_id=run_id,config_id=cfg_hash) for video in historical.get(str(directory.resolve()),[]))
        videos=list({v['path']:v for v in videos}.values())
        final_training_checkpoint=checkpoint;selected_checkpoint_hash=None;selected_checkpoint_paths=[]
        if protocol_valid:
            for record in audited.get('selected_evaluations',[]):
                candidate=directory/f"checkpoint_{int(record['step']):09d}.pkl"
                selected_checkpoint_paths.append(dict(step=record['step'],candidate_count=record.get('candidate_count'),path=str(candidate) if candidate.exists() else None,sha256=record.get('checkpoint_sha256')))
            if selected_checkpoint_paths:
                last_selected=max(selected_checkpoint_paths,key=lambda value:value['step'])
                if last_selected['path']:checkpoint=Path(last_selected['path']);selected_checkpoint_hash=last_selected['sha256']
        code_start=read_json(directory/'code_identity.start.json',{});code_end=read_json(directory/'code_identity.end.json',{})
        archive=directory/'source_start.tar.gz'
        if not archive.exists():archive=Path(code_start.get('archive_path',archive))
        archive_valid=bool(code_start.get('archive_verified') and archive.exists() and code_start.get('archive_sha256')==file_hash(archive))
        code_changed=status.get('code_changed_during_run')
        if code_changed is None and code_start and code_end:code_changed=code_start.get('tree_hash')!=code_end.get('tree_hash')
        actual=dict(run_id=run_id,config_id=cfg_hash,condition_id=cid,method=method,benchmark=task['benchmark'],task_id=task['id'],
          task=name,profile=cfg.get('profile','legacy_unspecified'),seed=cfg.get('seed',run.get('seed')),status=state,
          trained_budget_complete=completed and (cfg.get('steps') is None or step==cfg.get('steps')),training_protocol_complete=protocol_valid,source_selection=audited if protocol_valid else None,evaluation_checkpoint_steps=[r['step'] for r in audited.get('selected_evaluations',[])] if protocol_valid else [step],evaluation_present=bool(ev) or bool(policy_aggregates),video_present=bool(videos),score=score,metric=metric,
          raw_return=reward,normalized_score_x100=normalized,success_fraction=success,updates=step,
          actor_updates=counters.get('actor_updates'),critic_updates=counters.get('critic_updates'),value_updates=counters.get('value_updates'),
          sampled_transitions=counters.get('sampled_transitions'),training_environment_interactions=run.get('training_environment_interactions',run.get('online_training_interactions',status.get('online_interactions'))),
          evaluation_interactions=ev.get('evaluation_interactions',ev.get('eval_interactions')),evaluation_episodes=ev.get('episodes',cfg.get('eval_episodes')),
          elapsed_training_seconds=run.get('elapsed_seconds',status.get('elapsed_seconds',last.get('elapsed_seconds'))),dataset_sha256=data.get('raw_sha256',data.get('source_sha256',data.get('file_sha256',data.get('sha256',data.get('arrays_sha256'))))),
          dataset_count=data.get('train_transitions',data.get('count',data.get('size'))),source_commit=method_meta.get('source_commit',run.get('commit')),
          checkpoint_path=str(checkpoint) if checkpoint else None,checkpoint_sha256=selected_checkpoint_hash or ev.get('checkpoint_sha256',run.get('checkpoint_sha256')),final_training_checkpoint_path=str(final_training_checkpoint) if final_training_checkpoint else None,selected_checkpoint_paths=selected_checkpoint_paths,
          implementation_tree_hash=code_start.get('tree_hash'),source_archive_verified=archive_valid,code_changed_during_run=code_changed,code_provenance_status='verified_start_archive_unchanged' if archive_valid and code_changed is False else 'code_changed' if code_changed else 'historical_start_snapshot_unavailable',
          evidence_directory=str(directory),evaluation_path=ev_path,artifact_integrity=integrity,evaluation_summary=ev,scientific_limitations=invalid,
          record_type='measured_run',paper_reproduction_complete=False,missing_metric_reason=None if score is not None else 'No completed matching evaluation artifact')
        runs.append(dict(row=actual,config=cfg,metadata=method_meta,data=data,videos=videos,task=task,run=run))
        if len(policy_aggregates)>1:
            actual.update(score=None,metric='candidate_sweep_unselected',missing_metric_reason='Multiple prescribed candidate conditions; no test-selected winner')
            for aggregate in policy_aggregates:
                count=aggregate['candidate_count'];policy_cfg=deepcopy_config(cfg);policy_cfg['evaluation_candidate_count']=count
                policy_id=config_hash(policy_cfg);policy_row=deepcopy_config(actual);metrics=aggregate['metrics']
                normalized=metrics.get('mean_normalized_score',metrics.get('normalized_score_mean'));reward=metrics.get('mean_return',metrics.get('return_mean'));success=metrics.get('success')
                policy_row.update(run_id=run_id+':candidate'+str(count),config_id=policy_id,condition_id=condition_hash(policy_cfg),record_type='measured_policy_condition',parent_training_run_id=run_id,evaluation_candidate_count=count,score=normalized if normalized is not None else success*100 if success is not None else reward,metric='d4rl_normalized_score_x100' if normalized is not None else 'success_percent' if success is not None else 'raw_return',normalized_score_x100=normalized,raw_return=reward,success_fraction=success,missing_metric_reason=None,evaluation_checkpoint_steps=aggregate['checkpoint_steps'])
                runs.append(dict(row=policy_row,config=policy_cfg,metadata=method_meta,data=data,videos=[],task=task,run=run))
    return runs


def _hyper_row(config,identity,*,status,record_type,task):
    meta=config.get('metadata',config.get('source',{}));meta=meta if isinstance(meta,dict) else {}
    row=dict(config_id=identity,condition_id=condition_hash(config),method=config['method'],task_id=task['id'],benchmark=task['benchmark'],
      profile=config.get('profile'),status=status,record_type=record_type,modality=task.get('modality'),
      source_commit=meta.get('source_commit'),configuration_hash=identity)
    row.update({f'config.{k}':v for k,v in flatten(config).items()})
    return row


def _aggregates(run_rows):
    groups=defaultdict(list);result=[]
    for row in run_rows:
        if (row['trained_budget_complete'] or row.get('training_protocol_complete')) and row['score'] is not None and not row['scientific_limitations']:
            data_scope=row.get('dataset_sha256') or 'unverified:'+row['run_id']
            groups[(row['condition_id'],row['metric'],data_scope)].append(row)
    for (condition,metric,data_scope),group in groups.items():
        seeds=[r['seed'] for r in group]
        if len(set(seeds))!=len(seeds):continue # Preserve duplicates, never choose a favorable rerun.
        values=[r['score'] for r in group];n=len(values);mean=statistics.mean(values)
        std=statistics.stdev(values) if n>1 else None;se=std/math.sqrt(n) if std is not None else None;lo=hi=None
        if n>1:
            try:
                from scipy.stats import t
                delta=float(t.ppf(.975,n-1))*se;lo=mean-delta;hi=mean+delta
            except ImportError:pass
        identity=hashlib.sha256(canonical([condition,metric,data_scope]).encode()).hexdigest()
        result.append(dict(run_id='aggregate:'+identity,config_id=None,condition_id=condition,method=group[0]['method'],task_id=group[0]['task_id'],benchmark=group[0]['benchmark'],profile=group[0]['profile'],dataset_sha256=group[0].get('dataset_sha256'),record_type='training_seed_aggregate',status='measured',metric=metric,score=mean,seed_count=n,seed_values=seeds,training_seed_std=std,training_seed_sem=se,ci95_low=lo,ci95_high=hi,uncertainty_definition='Student-t95% over independent training seeds using the same frozen dataset; no episode replication',uncertainty_reason='One training seed' if n==1 else None,member_run_ids=[r['run_id'] for r in group],member_config_ids=[r['config_id'] for r in group],paper_reproduction_complete=False))
    return result


def _final_protocol(config,matching,runs_by_id):
    required=set(config['protocol']['seeds']);qualified={};failures=[]
    if config.get('profile')=='native_reproduction' and config.get('native_protocol_overrides'):
        return False,sorted(required),['Native source scientific protocol modified: '+', '.join(change['parameter'] for change in config['native_protocol_overrides'])]
    requirements=config.get('execution_requirements',{})
    unresolved=[str(value) for value in requirements.values() if 'pending' in str(value) or 'not_integrated' in str(value) or 'unresolved' in str(value)]
    if unresolved:return False,sorted(required),unresolved
    for row in matching:
        actual=runs_by_id[row['run_id']]['config']
        if actual.get('profile')=='native_reproduction' and actual.get('native_protocol_overrides'):continue
        required_release=config.get('protocol',{}).get('benchmark_version') if config.get('profile')=='native_reproduction' else None
        loaded=runs_by_id[row['run_id']]['data']
        if required_release and loaded.get('version',loaded.get('release'))!=required_release:continue
        if condition_configuration(actual)!=condition_configuration(config):continue
        if not (row['trained_budget_complete'] or row.get('training_protocol_complete')) or row['scientific_limitations']:continue
        if row['score'] is None and row['metric']!='candidate_sweep_unselected':continue
        audited=read_json(Path(row['evidence_directory'])/'protocol_evaluation.json',{})
        audited_valid=audited.get('complete') is True and audited.get('requested_budget')==config['steps'] and audited.get('completed_steps')==row['updates']
        if (row['updates']!=config['steps'] and not audited_valid) or row['training_environment_interactions']!=0:continue
        if not row['checkpoint_path'] or not row['artifact_integrity']:continue
        if not row.get('source_archive_verified') or row.get('code_changed_during_run') is not False:continue
        if not row['dataset_sha256']:continue
        evaluation=row['evaluation_summary'];episodes=row['evaluation_episodes']
        if not isinstance(episodes,int) or episodes!=config['eval_episodes']:continue
        rule=config['protocol']['checkpoint_rule']
        final_rule=('final' in rule.lower() and 'average' not in rule.lower())
        if not final_rule:
            audited=read_json(Path(row['evidence_directory'])/'protocol_evaluation.json',{})
            if audited.get('checkpoint_rule')!=rule or not audited_valid:
                failures.append('Required source checkpoint/candidate aggregation evidence missing');continue
        if row['seed'] in qualified:
            failures.append('Duplicate final seed runs require a preregistered resolution');qualified[row['seed']]=None
        else:qualified[row['seed']]=row
    found={seed for seed,row in qualified.items() if row is not None}
    complete=required<=found and not failures
    if complete and len({qualified[seed]['dataset_sha256'] for seed in required})!=1:
        failures.append('Final training seeds used different frozen dataset identities');complete=False
    if complete:
        # One locked upper-median training-seed representative per condition
        # (and per explicitly reported candidate setting), not one per seed.
        candidates=config.get('protocol',{}).get('evaluation_candidate_sweep') or [None]
        for candidate in candidates:
            scored=[]
            for seed in required:
                row=qualified[seed];score=row['score']
                if candidate is not None:
                    aggregate=next((item for item in (row.get('source_selection') or {}).get('aggregates',[]) if item.get('candidate_count')==candidate),None)
                    metrics=aggregate.get('metrics',{}) if aggregate else {}
                    score=next((metrics[key] for key in ('normalized_score_mean','mean_normalized_score','success','return_mean','mean_return','reward_mean') if metrics.get(key) is not None),None)
                if score is None:break
                scored.append((float(score),seed,row))
            if len(scored)!=len(required):
                failures.append(f'Missing training-seed scores for representative video candidate {candidate}');continue
            representative=sorted(scored,key=lambda item:(item[0],item[1]))[len(scored)//2][2]
            step=max(representative.get('evaluation_checkpoint_steps') or [representative['updates']])
            videos=runs_by_id[representative['run_id']]['videos']
            valid=[video for video in videos if (video.get('step')==step or (representative['checkpoint_sha256'] and video.get('checkpoint_sha256')==representative['checkpoint_sha256']))
                   and (candidate is None or video.get('inference_cost_per_policy_call',{}).get('candidate_count')==candidate)]
            if not valid:failures.append(f'Locked upper-median representative video missing for seed {representative["seed"]}, candidate {candidate}')
            else:representative.setdefault('representative_video_candidates',[]).append(candidate)
        complete=not failures
    if complete:
        for seed in required:qualified[seed]['paper_reproduction_complete']=config['profile']=='native_reproduction'
    return complete,sorted(required-found),failures


def export_experiments(outputs,out,*,rows=None,methods=METHODS,include_plans=True,profile='native_reproduction'):
    outputs=Path(outputs);out=Path(out);out.mkdir(parents=True,exist_ok=True);rows=inventory() if rows is None else rows
    runs=collect_runs(outputs,rows);run_rows=[r['row'] for r in runs];hyper={};resolved={};provenance=[];coverage=[];videos=[];planned=[]
    actual_by_condition=defaultdict(list);runs_by_id={r['row']['run_id']:r for r in runs}
    for run in runs:
        row=run['row']
        if row['record_type']=='measured_run':actual_by_condition[(row['method'],row['task_id'])].append(row)
        cfg=run['config'];identity=row['config_id'];resolved[identity]=cfg
        hyper[identity]=_hyper_row(cfg,identity,status=row['status'],record_type='executed_configuration',task=run['task'])
        for key,value in flatten(cfg).items():provenance.append(dict(config_id=identity,parameter=key,value_json=canonical(value),value_type=type(value).__name__,source=str(Path(row['evidence_directory'])/'config.json'),source_commit=row['source_commit'],source_key=key,priority=1000,reason='Exact saved configuration producing this run; not reconstructed from current defaults'))
        if row['record_type']=='measured_policy_condition':
            for p in provenance:
                if p['config_id']==identity and p['parameter']=='evaluation_candidate_count':p.update(source=str(Path(row['evidence_directory'])/'protocol_evaluation.json'),reason='Explicit measured candidate condition; no winning test candidate selected')
        videos.extend(run['videos'])
    for task in rows:
        for method in methods:
            role=task.get('role','training_dataset');continuous=task.get('action_space')=='continuous';eligible=role=='training_dataset' and continuous
            measured=actual_by_condition.get((method,task['id']),[])
            complete=[r for r in measured if r['trained_budget_complete'] and r['evaluation_present']]
            reason=task.get('blocking_reason');status='pending';compatibility='compatible_continuous' if continuous else 'incompatible_unchanged_continuous_policy'
            if not continuous:status='incompatible';reason='Unchanged continuous policy cannot represent the registered discrete action space'
            elif role!='training_dataset':status='non_training_source';reason=reason or ('Alias retained without double-counting' if role=='render_alias' else 'Raw simulator preprocessing source, not a separate training dataset')
            elif task.get('backend')=='real_robot':status='blocked_live_evaluation';reason=reason or 'Corresponding real robot unavailable for live evaluation'
            elif complete:status='measured_runs_present_final_protocol_pending'
            elif measured:status='incomplete_runs_present'
            else:reason=reason or 'Execution pending; all8 GPUs authorized, with task scheduling and data prerequisites still required'
            config_id=None;required_seeds=None;final_complete=False;missing_final_seeds=None;protocol_failures=[]
            if include_plans and eligible:
                resolution=resolve_config(method,task,profile=profile);cfg=resolution['config'];identity=resolution['config_hash'];config_id=identity;required_seeds=cfg['protocol']['seed_count']
                resolved.setdefault(identity,cfg)
                hyper.setdefault(identity,_hyper_row(cfg,identity,status='configured_not_executed',record_type='planned_configuration',task=task))
                for p in resolution['provenance']:
                    provenance.append(dict(config_id=identity,parameter=p['parameter'],value_json=canonical(p['value']),value_type=type(p['value']).__name__,source=p['source'],source_commit=p['source_commit'],source_key=p['source_key'],priority=p['priority'],reason=p['reason']))
                planned.append((task,cfg,identity))
                final_complete,missing_final_seeds,protocol_failures=_final_protocol(cfg,measured,runs_by_id)
                if final_complete:status='complete_final_protocol';reason=None
            coverage.append(dict(method=method,task_id=task['id'],benchmark=task['benchmark'],release=task.get('release'),environment=task.get('environment'),dataset=task.get('dataset'),dataset_version=task.get('dataset_version'),modality=task.get('modality'),protocol=task.get('protocol','reward_single_task'),role=role,action_space=task.get('action_space'),scientific_compatibility=compatibility,execution_target=eligible,implementation_status=task.get('implementation_status'),execution_status=status,blocking_reason=reason,backend=task.get('backend'),data_availability=task.get('data_availability'),official_source=task.get('official_source'),expected_transition_count=task.get('transition_count'),dataset_sha256=task.get('dataset_sha256'),config_id=config_id,required_training_seeds=required_seeds,measured_runs=len(measured),completed_training_evaluations=len(complete),verified_policy_videos=sum(r['video_present'] for r in complete),complete_final_protocol=final_complete,missing_final_training_seeds=missing_final_seeds,protocol_failures=protocol_failures))
    # Deduplicate identical provenance if an actual immutable config is also a plan.
    provenance=list({(p['config_id'],p['parameter']):p for p in provenance}.values())
    aggregate_rows=_aggregates(run_rows)
    for aggregate in aggregate_rows:
        cfg=deepcopy_config(resolved[aggregate['member_config_ids'][0]])
        for key in ('seed','output','run_id','priority','dataset_dir','source_config_path'):cfg.pop(key,None)
        cfg['training_seeds']=aggregate['seed_values'];cfg['member_configuration_ids']=aggregate['member_config_ids']
        identity=config_hash(cfg);aggregate['config_id']=identity;resolved[identity]=cfg
        task=next(r['task'] for r in runs if r['row']['run_id']==aggregate['member_run_ids'][0])
        hyper[identity]=_hyper_row(cfg,identity,status='measured_seed_aggregate',record_type='aggregate_configuration',task=task)
        for key,value in flatten(cfg).items():provenance.append(dict(config_id=identity,parameter=key,value_json=canonical(value),value_type=type(value).__name__,source=aggregate['member_config_ids'],source_commit=None,source_key=key,priority=1000,reason='Identical scientific configuration across explicitly listed independent training seeds'))
    results=run_rows+aggregate_rows
    for row in results:
        if row['config_id'] not in hyper:raise AssertionError('Orphan measured run configuration')
    for identity,cfg in resolved.items():
        if config_hash(cfg)!=identity:raise AssertionError('Configuration hash mismatch')
    with (out/'resolved_configs.jsonl').open('w') as stream:
        for identity,cfg in sorted(resolved.items()):stream.write(canonical(dict(config_id=identity,config=cfg))+'\n')
    tables={
      'task_hyperparameters.csv':write_csv(out/'task_hyperparameters.csv',hyper.values(),('config_id',)),
      'hyperparameter_provenance.csv':write_csv(out/'hyperparameter_provenance.csv',provenance,('config_id','parameter')),
      'results.csv':write_csv(out/'results.csv',results,('run_id',)),
      'coverage.csv':write_csv(out/'coverage.csv',coverage,('method','task_id')),
      'videos.csv':write_csv(out/'videos.csv',videos,('run_id','path'))}
    pilots=read_json(outputs/'expansion/simple_diffusion_pilots.json',{}).get('rows',[])
    rates={p['method']:p['steady_update_mean_seconds'] for p in pilots}
    measured_rates={method:dict(seconds_per_update=rate,task='d4rl:halfcheetah-medium-v2',source='expansion/simple_diffusion_pilots.json',device='cpu',scope='native task architecture and batch,1000-update integration') for method,rate in rates.items()}
    flow_summary=read_json(outputs/'expansion/shared_harness_flow_native1000/summary.json',{})
    for pilot in flow_summary.get('runs',[]):
        method=pilot['method']
        if method not in methods or pilot.get('status')!='complete':continue
        directory=Path(pilot['output']);timings=[]
        for line in (directory/'metrics.jsonl').read_text().splitlines():
            value=json.loads(line)
            if 'synchronized_window_seconds_per_update' in value:timings.append(value['synchronized_window_seconds_per_update'])
        if timings:measured_rates[method]=dict(seconds_per_update=timings[-1],task=pilot['task'],source=str(directory/'metrics.jsonl'),device='cpu',scope='native architecture integration final window; exact pilot configuration may differ from task native setting, notablyBDPOT50vsD4RLT5')
    mixed_proxy=sum(cfg['steps']*cfg['protocol']['seed_count']*measured_rates[cfg['method']]['seconds_per_update'] for task,cfg,_ in planned if cfg['method'] in measured_rates)/3600
    proxy=sum(cfg['steps']*cfg['protocol']['seed_count']*rates[cfg['method']] for task,cfg,_ in planned if cfg['method'] in rates)/3600
    eligible=[r for r in coverage if r['execution_target']]
    final=bool(eligible) and include_plans and all(r['complete_final_protocol'] for r in eligible)
    summary=dict(final=final,final_reason='Every eligible condition has matching budgets, independent seeds, source evaluation rules and videos' if final else 'Full compatible matrix and native protocols remain unfinished; integration runs do not satisfy final budgets/seeds/videos',
      inventory_rows=len(rows),methods=len(methods),matrix_rows=len(coverage),continuous_training_task_rows=sum(r.get('role')=='training_dataset' and r.get('action_space')=='continuous' for r in rows),
      execution_target_conditions=len(eligible),incompatible_rows=sum(r['execution_status']=='incompatible' for r in coverage),non_training_source_rows=sum(r['execution_status']=='non_training_source' for r in coverage),
      protocol_target_counts=dict(Counter(r['protocol'] for r in eligible)),actual_run_count=sum(r['record_type']=='measured_run' for r in run_rows),measured_policy_condition_count=sum(r['record_type']=='measured_policy_condition' for r in run_rows),training_seed_aggregates=len(results)-len(run_rows),verified_video_count=len(videos),
      completed_runs_without_verified_video=[r['run_id'] for r in run_rows if r['trained_budget_complete'] and r['evaluation_present'] and not r['video_present']],
      planned_training_run_count=sum(c['protocol']['seed_count'] for _,c,_ in planned),tables=tables,
      gpu_allocation='All8 GPUs authorized by user; physical assignment and measured full-budget calibration are recorded separately',
      video_requirement_scope='One locked upper-median training seed by score then seed per baseline/task/protocol/candidate condition; per-run missing-video list is diagnostic only',
      compute_estimate=dict(cpu_halfcheetah_six_method_rate_proxy_hours=proxy,cpu_mixed_task_all_method_rate_proxy_hours=mixed_proxy,measured_methods=sorted(measured_rates),unmeasured_methods=sorted(set(methods)-set(measured_rates)),measured_rates=measured_rates,full_matrix_estimate_hours=None,
        caveat='Conditional rate proxies from1000-update CPU HalfCheetah and maze pilots; per-task architectures, batch sizes, dimensions/images/sequences/shards can materially change cost. BDPOmaze pilot hasT50 vsD4RLT5 and its RL rate also overestimates behavior-only pretraining. No GPU throughput is inferred; a calibrated full-matrix estimate requires matching task-family/device pilots.'),
      dataset_storage_estimate_bytes=None,dataset_storage_reason='No guess from nominal transition counts; many image/raw/100M artifacts are not locally downloaded and verified')
    (out/'export_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    return summary
