"""Task-specific configuration resolution, provenance, and immutable identities.

This module is standard-library only. A published setting is a reference, not a
completed run; an absent native protocol becomes an explicitly labeled port.
"""
from copy import deepcopy
from functools import lru_cache
import dataclasses
import hashlib
import json
from pathlib import Path
from doublemdp.registry import METHODS, PROTOCOLS, ROOT, RQL_METHODS, merge_config, method_spec
from doublemdp.benchmarks.inventory import resolve


def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)
def config_hash(config):return hashlib.sha256(canonical(config).encode()).hexdigest()


def flatten(value,prefix=''):
    if isinstance(value,dict):
        result={}
        for key,child in sorted(value.items()):result.update(flatten(child,f'{prefix}.{key}' if prefix else key))
        return result
    return {prefix:value}


@lru_cache(maxsize=32)
def _cached_json(path,modified,size):return json.loads(Path(path).read_text())
def read_json(path,default=None):
    path=Path(path)
    if not path.exists():return deepcopy(default)
    if path.resolve().is_relative_to(ROOT/'configs'):
        stat=path.stat();return _cached_json(str(path),stat.st_mtime_ns,stat.st_size)
    # Run artifacts change rapidly; coarse filesystem mtimes are not identities.
    return json.loads(path.read_text())


def method_definition(method):
    return method_spec(method)


_OPERATIONAL_FIELDS={'seed','output','run_id','priority','dataset_dir','dataset','shard_manifest','source_config_path','interpreter',
    'device','save_interval','log_interval','keep_checkpoints','record_video','video_width','video_height',
    'video_size','video_stride','video_fps','video_camera','video_output','config_reference','checkpoint_reference',
    '_loaded_checkpoint_identity','native_expected_hash','native_protocol_overrides','native_source_protocol_unchanged'}


def condition_configuration(config):
    """Keep science while removing known execution/storage fields, never unknown knobs."""
    clean={key:deepcopy(value) for key,value in config.items() if key not in _OPERATIONAL_FIELDS}
    if isinstance(clean.get('agent'),dict):clean['agent'].pop('device',None)
    if isinstance(clean.get('execution'),dict):
        for key in ('device','allocated_gpu','runtimes','render'):clean['execution'].pop(key,None)
        if not clean['execution']:clean.pop('execution')
    if isinstance(clean.get('data_options'),dict):
        for key in ('path','manifest_path','cache_dir','dataset_dir'):clean['data_options'].pop(key,None)
    return clean


def condition_hash(config):
    """Group independent seeds across physical GPU/device and storage assignments."""
    return config_hash(condition_configuration(config))


def native_scientific_configuration(config):
    """Source identity; new non-operational options are scientific by default.

    This deliberately covers all evaluation/backend options and top-level data
    switches, rather than maintaining an incomplete list of discovered knobs.
    """
    science=condition_configuration(config)
    agent=deepcopy(config['agent']);agent.pop('device',None)
    protocol=deepcopy(config['protocol'])
    for top,nested in (('steps','training_steps'),('batch_size','batch_size'),('eval_episodes','eval_episodes'),
                       ('eval_interval','eval_interval'),('evaluation_seed','evaluation_seed')):
        protocol[nested]=config[top]
        science.pop(top,None)
    options={key:value for key,value in config.get('data_options',{}).items()
             if key not in ('path','manifest_path','cache_dir','dataset_dir')}
    science.update(agent=agent,protocol=protocol,data_options=options)
    return science


def _task_name(task):return task.get('api_name') or task['id'].split(':',1)[-1]


def _native(method,task,source_profile=None,spec=None):
    name=_task_name(task);spec=method_definition(method) if spec is None else spec
    if method in ('adjointer', 'fin'):
        # Reuse the base algorithm's full task setup, never its reported score.
        base = _native('rql' if method == 'adjointer' else 'fbrac', task, source_profile)
        if base:
            base = deepcopy(base)
            base['agent']['agent_name'] = method
            custom = spec.get('task_overrides', {}).get(name, {})
            for parameter in spec.get('task_parameter_sources', {}):
                base['agent'][parameter] = custom.get('agent', {}).get(parameter, spec['agent'][parameter])
            base.setdefault('parameter_provenance', {}).update(custom.get('parameter_provenance', {}))
            base['reference'] = dict(score=None, reason=f'Custom {method} algorithm; no published result')
            return base
        return None
    simple=read_json(ROOT/'configs/sources_simple_diffusion.json',{}).get('native_profiles',[])
    candidates=[p for p in simple if p['method']==method and p['task']==name]
    suffix='paper_budget' if source_profile=='paper_budget' else 'current_code'
    candidate=next((p for p in candidates if p['profile'].endswith(suffix)),None)
    if candidate:
        return dict(agent=candidate['agent'],protocol=candidate['protocol'],source=candidate['source_file'],
          reference=dict(score=candidate['published_normalized_score'],metric='d4rl_normalized_score_x100',
          reason=candidate['published_score_reason'],url=candidate['paper_url'],table=candidate['paper_table']),
          parameter_provenance=candidate['parameter_provenance'],protocol_parameter_provenance=candidate.get('protocol_parameter_provenance',{}),variant=candidate['profile'])
    if method=='bdpo':
        manifest=read_json(ROOT/'configs/bdpo_original_manifest.json',{})
        row=next((p for p in manifest.get('tasks',[]) if p['task']==name),None)
        if row:
            result=dict(agent=deepcopy(row['config']),protocol=dict(training_steps=row['config']['pretrain_steps']+row['config']['train_steps'],batch_size=row['config']['batch_size'],seeds=manifest['seeds'],eval_episodes=row['eval_episodes'],eval_interval=row['eval_interval'],checkpoint_rule=manifest['selection_rule'],reward_preprocessing=row['reward_transform'],observation_normalization=row['norm_obs'],action_clip_epsilon=row['clip_eps'],sampling='source_scan'),source='configs/bdpo_original_manifest.json',reference=dict(score=row['paper_normalized_mean'],uncertainty=row['paper_normalized_std'],metric='d4rl_normalized_score_x100',url=manifest['paper'],uncertainty_definition='standard_deviation_across_training_seeds'),variant='official_code')
            if source_profile=='source_loop':
                from doublemdp.agents.diffusion.bdpo.schedule import source_loop_settings
                result['agent'],extra=source_loop_settings(result['agent'],row['eval_interval'])
                result['protocol'].update(extra);result['variant']='source_loop'
                source_record=dict(file='third_party/flow-rl/examples/offline/main_d4rl.py',commit=manifest['commit'],key='train: inclusive ranges, pre-update evaluation, statistics batch consumption')
                result['protocol_parameter_provenance']={key:deepcopy(source_record) for key in flatten(extra)}
                result['parameter_provenance']={'pretrain_steps':deepcopy(source_record)}
            return result
    if method=='rql':
        manifest=read_json(ROOT/'configs/rql_ogbench_manifest.json',{})
        row=next((p for p in manifest.get('tasks',[]) if p['env']==name),None)
        if row:
            required_shards=row.get('dataset',{}).get('shards',1)
            if bool(required_shards>1)!=bool(task.get('shards',1)>1):return None
            budget=source_profile or 'official_code'
            ref=row['paper_reference']
            return dict(agent=row['agent'],protocol=dict(training_steps=row['training_budgets'][budget],batch_size=row['batch_size'],seeds=row['seeds'],eval_episodes=row['eval_episodes'],eval_interval=row['eval_interval'],checkpoint_rule=row['checkpoint_selection']['local'],sampling=row['preprocessing']['sampling'],reward_preprocessing=row['preprocessing']['reward_transform'],benchmark_version=manifest['ogbench_version'],evaluation_seed=row.get('evaluation_seed',1729)),data=dict(sparse=row.get('sparse',False),dataset_scale='100m' if required_shards>1 else '1m'),source=row['source_config'],reference=dict(score=ref['score_percent'],interval=ref['ci95_percent'],metric='success_percent',url=ref['source']),variant=budget)
    override=spec.get('task_overrides',{}).get(name)
    if override:
        scale=override.get('data',{}).get('dataset_scale')
        if scale=='100m' and task.get('shards',1)<2:return None
        if scale=='1m' and task.get('shards',1)>1:return None
        flow=read_json(ROOT/'configs/sources_flow.json',{}).get('methods',{}).get(spec.get('method',method),{})
        reference=next((r for r in flow.get('references',[]) if r['task']==name),{})
        return dict(agent=merge_config(spec['agent'],override.get('agent',{})),protocol=override.get('protocol',{}),
          source=override.get('source',flow.get('default_parameter_source',f'configs/methods/{method}.json')),
          data=override.get('data',{}),reference=dict(score=reference.get('reported_score'),uncertainty=reference.get('reported_uncertainty'),metric=reference.get('metric'),url=reference.get('source_url'),table=reference.get('table'),uncertainty_definition=reference.get('uncertainty_definition'),reason=None if reference else 'No published reference in inspected source ledger'),variant=spec['metadata']['source_variant'])
    return None


def _normal_protocol(protocol,agent):
    p=deepcopy(protocol)
    p['training_steps']=p.get('training_steps',p.get('updates',p.get('actor_updates',agent.get('max_steps',1000000))))
    p['batch_size']=p.get('batch_size',agent.get('batch_size',256))
    seeds=p.get('seeds',p.get('training_seed_values'))
    count=p.get('seed_count',p.get('training_seeds',5))
    p['seeds']=seeds if seeds is not None else list(range(count));p['seed_count']=len(p['seeds'])
    p['eval_episodes']=p.get('eval_episodes',100)
    p['checkpoint_rule']=p.get('checkpoint_rule',p.get('evaluation_rule','final_requested_budget'))
    p['training_environment_interactions']=0
    p['evaluation_seed']=p.get('evaluation_seed',p.get('eval_seed',20261102))
    return p


def task_spec(task):
    if dataclasses.is_dataclass(task):task=dataclasses.asdict(task)
    if isinstance(task,str) and task.startswith('toy:'):
        name=task.split(':',1)[1]
        task=dict(id=task,benchmark='toy',environment=name,dataset=name,modality='state',release='expanded_v1',action_space='continuous',role='training_dataset',protocol='reward_single_task')
    if isinstance(task,dict):
        task=deepcopy(task)
        task.setdefault('id',f"{task.get('benchmark','toy')}:{task.get('environment',task.get('name',task.get('task')))}")
        task.setdefault('benchmark',task['id'].split(':',1)[0]);task.setdefault('release','explicit_custom')
        task.setdefault('environment',task['id'].split(':',1)[-1]);task.setdefault('dataset',task['environment'])
        task.setdefault('modality','state');task.setdefault('action_space','continuous');task.setdefault('role','training_dataset')
        return task
    return resolve(task)


def resolve_config(method,task,profile='controlled_comparison',overrides=None,seed=0,source_profile=None,source_variant=None):
    if profile not in PROTOCOLS:raise ValueError(f'Unknown scientific profile: {profile}')
    if source_profile=='advanced' and source_variant is None:source_variant='advanced'
    task=task_spec(task);spec=method_definition(method)
    if source_variant:
        if source_variant not in spec.get('variants',{}):raise ValueError(f'Unknown {method} variant: {source_variant}')
        spec=merge_config(spec,spec['variants'][source_variant])
    native=_native(method,task,source_profile,spec)
    metadata=deepcopy(spec['metadata']);source=f'configs/methods/{method}.json'
    agent=deepcopy(spec['agent']);origin='method_default';priority=20
    protocol={};reference=dict(score=None,reason='No exact published native task/modality protocol')
    if native:
        agent=merge_config(agent,native['agent']);protocol=deepcopy(native['protocol']);reference=native['reference'];source=native['source'];origin='exact_task_author_or_paper_profile';priority=100
        if spec.get('task_defaults_from'):
            origin=f"Custom task defaults derived from {spec['task_defaults_from']['method']}; see {source}"
        if spec.get('task_overrides_origin'):
            origin=f"{spec['task_overrides_origin']}; see {source}"
    elif method=='bdpo':
        # Its registry default is the unbounded illustrative toy, not a sensible
        # bounded-action benchmark initialization. Use its actual D4RL profile.
        anchor=_native(method,dict(id='d4rl:halfcheetah-medium-v2'))
        agent=deepcopy(anchor['agent']);protocol=deepcopy(anchor['protocol']);source=anchor['source'];origin='new_port_from_bounded_action_d4rl';priority=30
    if native and method=='idql' and 'training_fraction' in protocol:protocol.setdefault('split_seed',20261102)
    if native and method=='idql' and source_profile=='paper_budget':
        agent.update(training_schedule='paper_separate_2_to_1',paper_actor_batch_size=1024,paper_critic_batch_size=256)
        protocol.update(status='implemented_paper_budget_on_corrected_source_kernels',sampling='independent uniform actor and critic batches; actor each iteration, critic/value every second',reward_preprocessing='subtract1' if 'antmaze' in _task_name(task) else 'return_range_x1000',action_clip_epsilon=1e-5,eval_interval=250000)
    goal_conditioned=str(task.get('protocol','')).startswith('goal_conditioned')
    if method == 'fac' and goal_conditioned:
        raise ValueError('FAC caches densities of fixed observation/action rows; dynamically resampled goals require a separately specified conditional-density protocol')
    effective=profile if native or profile!='native_reproduction' else 'established_or_new_port'
    if effective=='native_reproduction' and (spec.get('task_defaults_from') or spec.get('task_overrides_origin')):
        effective='established_or_new_port'
    if goal_conditioned and effective=='native_reproduction':effective='established_or_new_port'
    protocol=_normal_protocol(protocol,agent)
    if effective!='native_reproduction':
        protocol={key:protocol[key] for key in ('training_steps','batch_size','training_environment_interactions')}
        protocol.update(seeds=list(range(5)),seed_count=5,eval_episodes=100,checkpoint_rule='final_requested_budget',sampling='common_uniform_eligible_transition_or_sequence_start',reward_preprocessing='saved_benchmark_rewards_no_transform',evaluation_seed=20261102,training_fraction=1.,validation_fraction=0.,observation_normalization=False,action_normalization='none',action_clip_epsilon=1e-5,benchmark_version=task['release'])
        if method=='idql':
            for key in ('training_schedule','paper_actor_batch_size','paper_critic_batch_size'):agent.pop(key,None)
        if method in RQL_METHODS:agent['h']=1
        if 'horizon_length' in agent:agent['horizon_length']=1
        reference=dict(score=None,reason='Controlled comparison or new port; source reference is not an identical protocol',closest_native_reference=reference if native else None)
    native_data=deepcopy(native.get('data',{})) if native else {}
    data_options={}
    if effective=='native_reproduction':
        if method in (*RQL_METHODS,'fql','ifql','qflow','qam','fbrac','fin','fac','qsm_offline_port'):
            # RQL/FQL/Q-Flow/FAC evaluate after update1; the QAM-family
            # source loop evaluates only intervals/final.
            protocol['evaluation_at_first_update']=method in (*RQL_METHODS,'fql','ifql','qflow','fac')
        if task.get('benchmark')=='ogbench' and protocol.get('benchmark_version'):data_options['protocol_version']=protocol['benchmark_version']
        if 'frame_stack' in native_data:data_options['frame_stack']=native_data['frame_stack']
        if 'p_aug' in native_data:protocol['image_augmentation']=dict(probability=native_data['p_aug'],padding=3,paired=True)
        if native_data.get('sparse'):protocol['reward_preprocessing']='negative_indicator'
        if native_data.get('dataset_scale')=='100m':
            if task.get('shards',0)<2:raise ValueError('Native100M setting requires the matching verified multi-shard dataset')
            data_options.update(sampling_schedule='source_cyclic',shard_interval=1000)
    if goal_conditioned:
        oracle=task['protocol']=='goal_conditioned_oracle_goal'
        data_options['goal_sampling']=dict(sampler='ogbench_gcdataset_v1',current=.2,future=.5,random=.3,
                                          geometric=True,discount=.99,negative_reward=True)
        protocol['goal_conditioning']=dict(name='common_gciql_value_goals_oracle_goal_v1' if oracle else 'common_gciql_value_goals_v1',
            status='explicit_new_port',transition_horizon=1,source_commit='572788d97c2a6225b8edb7c420e304c04d1b3459',
            parameter_source='OGBench1.2 impls/agents/gciql.py value-goal defaults',
            sampler_source='OGBench1.2 impls/utils/datasets.py GCDataset.sample_goals',
            adaptation='One shared sampled goal for actor and critic across all13; source GC-IQL uses separate actor goals',
            oracle_goal=oracle,policy_state='legitimate observations only; oracle representation is an explicit goal input' if oracle else 'legitimate observations and observation-space goals')
    if task.get('modality')=='image':
        if not (method == 'fac' and effective == 'native_reproduction'):
            metadata['source_variant']=metadata.get('image_port_variant','explicit_image_port')
        if method in ('fql','ifql','fac'):agent['encoder']='impala_small'
    metadata['candidate_count']=agent.get('eval_num_samples',agent.get('candidate_count',agent.get('N',agent.get('num_action_samples',metadata.get('candidate_count')))))
    if method == 'mvp':
        metadata['candidate_count'] = agent['actor_num_samples']
    metadata['action_chunk_length']=agent.get('h',agent.get('horizon_length',1) if agent.get('action_chunking') else 1)
    if method in ('dac','idql','diffusion_ql','bdpo'):metadata['inner_steps']=agent.get('T',agent.get('n_timesteps',agent.get('diffusion',{}).get('steps',metadata.get('inner_steps'))))
    data={k:deepcopy(task.get(k)) for k in ('id','benchmark','release','source_commit','environment','task','dataset','dataset_version','dataset_type','hdf5_type','modality','action_space','reward_convention','evaluation_horizon','observation_keys','camera_names','image_resolution','protocol','shards','dataset_sha256')}
    data['expected_transition_count']=task.get('transition_count');data['actual_transition_count']=None
    required_release=protocol.get('benchmark_version') if effective=='native_reproduction' else None
    data['required_benchmark_release']=required_release
    data['backend_requirement_status']='source_version_unresolved' if effective=='native_reproduction' and protocol.get('benchmark_version_reason') else 'requires_separate_source_version' if required_release and required_release!=task['release'] else 'inventory_release'
    data['source_benchmark_version_reason']=protocol.get('benchmark_version_reason')
    config=dict(method=method,profile=effective,requested_profile=profile,source_profile=source_profile or (native['variant'] if native else None),
      strict_offline=True,seed=seed,env=_task_name(task),source_variant=source_variant,entry_point=spec['entry_point'],agent=agent,metadata=metadata,data=data,data_options=data_options,source_data_requirements=native_data,protocol=protocol,
      steps=protocol['training_steps'],batch_size=protocol['batch_size'],eval_episodes=protocol['eval_episodes'],
      eval_interval=protocol.get('eval_interval',10000),save_interval=protocol.get('eval_interval',10000),log_interval=1000,keep_checkpoints=True,record_video=True,
      evaluation_seed=protocol.get('evaluation_seed',20261102),reference=reference,
      evaluation_rng_protocol='isolated_all_domains_v2',evaluation_rng_options={},
      evaluation_rng_source_relation='Explicit shared held-out evaluation extension; distinct from source training-global-RNG-coupled evaluation',
      development=dict(max_configurations=3,training_seeds=[100,101],updates_per_configuration_seed=100000,evaluation_episodes=20,
        total_training_updates_budget=600000,selection='development episodes only; lock config before final seeds',status='not_started') if effective!='native_reproduction' else None)
    config['execution_requirements']=dict(goal_conditioning='configured_explicit_common_goal_port' if goal_conditioned else 'not_required',native_scheduler=protocol.get('status','resolved'),backend_release=data['backend_requirement_status'])
    from doublemdp.agents.common.target_learning import options as target_options
    config['agent']['target_learning']=target_options(config['agent'])
    config['diagnostics']=dict(enabled=True,batch_size=256,seed=1729,interval=None)
    from doublemdp.experiments.dataset_size import DEFAULTS as DATASET_SUBSET_DEFAULTS
    config['dataset_subset']=dict(DATASET_SUBSET_DEFAULTS)
    from doublemdp.visualization.pointmaze_actor import PROVIDERS
    if method in PROVIDERS and data['id'].startswith('ogbench:pointmaze-') and data.get('modality') != 'image':
        from doublemdp.visualization.pointmaze import DEFAULTS
        config['visualization'] = dict(pointmaze=dict(DEFAULTS))
    expected_native=native_scientific_configuration(config) if effective=='native_reproduction' else None
    provenance={key:dict(parameter=key,value=value,source=source,source_commit=metadata['source_commit'],source_key=key,
                         priority=priority,reason=origin) for key,value in flatten(config).items()}
    for key in provenance:
        if key.startswith('dataset_subset.'):
            provenance[key].update(source='doublemdp/experiments/dataset_size.py', source_commit=None,
                priority=10, reason='Opt-in whole-trajectory dataset ablation; full data by default')
        if key.startswith('visualization.pointmaze.'):
            provenance[key].update(source='doublemdp/visualization/pointmaze.py', source_commit=None,
                priority=10, reason='Fixed spatial diagnostic settings; not an optimization hyperparameter')
        if key.startswith('agent.target_learning.') or key.startswith('diagnostics.'):
            provenance[key].update(source='doublemdp/agents/common/target_learning.py' if key.startswith('agent.') else 'doublemdp/evaluation/bellman.py',
                source_commit=None, priority=10,
                reason='Shared opt-in value-learning defaults or fixed diagnostic protocol; not a baseline author setting')
    for key in ('save_interval','log_interval','keep_checkpoints','record_video'):
        provenance[key].update(source='doublemdp/experiments/configuration.py',source_commit=None,source_key=key,priority=10,reason='Explicit shared harness storage/logging/video default')
    for key in ('evaluation_rng_protocol','evaluation_rng_source_relation'):
        provenance[key].update(source='doublemdp/experiments/configuration.py',source_commit=None,source_key=key,priority=10,
                               reason='Explicit shared held-out evaluation RNG extension, not an author-source parameter; saved historical evaluations remain legacy')
    if 'evaluation_at_first_update' in protocol:
        repository='rql' if method in RQL_METHODS else 'fql' if method=='ifql' else 'qam' if method in ('fbrac','fin','qsm_offline_port') else method
        provenance['protocol.evaluation_at_first_update'].update(source=f'third_party/{repository}/main.py',
            source_commit=metadata['source_commit'],source_key='offline evaluation condition after optimizer update',
            priority=100,reason='Pinned source loop: update1 plus intervals for RQL/FQL/Q-Flow/FAC; intervals/final only for the QAM family')
        if method == 'mvp':
            provenance['protocol.evaluation_at_first_update'].update(
                source=f"{metadata['source_repository']}/blob/{metadata['source_commit']}/main.py",
                reason='The released MVP offline loop evaluates at scheduled intervals and the final step')
    if native:
        for parameter,record in native.get('parameter_provenance',{}).items():
            key='agent.'+parameter
            if key in provenance:provenance[key].update(source=record['file'],source_commit=record.get('commit'),source_key=record['key'],priority=100,reason=record.get('reason','Exact source task parameter'))
        for parameter,record in native.get('protocol_parameter_provenance',{}).items():
            for key in ('protocol.'+parameter,parameter):
                if key in provenance:provenance[key].update(source=record['file'],source_commit=record.get('commit'),source_key=record['key'],priority=100,reason='Exact source evaluation schedule, converted to actual optimizer steps')
    if effective!='native_reproduction':
        for key in ('protocol.seeds','protocol.seed_count','protocol.eval_episodes','protocol.checkpoint_rule','protocol.sampling','protocol.reward_preprocessing','development'):
            for parameter,value in flatten(config).items():
                if parameter==key or parameter.startswith(key+'.'):provenance[parameter]=dict(parameter=parameter,value=value,source='doublemdp_expansion_coding_prompt.txt §§5-6; declared bounded development policy',source_commit=None,source_key=parameter,priority=200,reason='controlled/new-port protocol requirement')
    if overrides:
        config=merge_config(config,overrides)
        for key,value in flatten(overrides).items():provenance[key]=dict(parameter=key,value=value,source='explicit resolved experiment override',source_commit=None,source_key=key,priority=1000,reason='Recorded override; native claims require review if source semantics changed')
    if method == 'mvp':
        config['metadata']['candidate_count'] = config['agent']['actor_num_samples']
    if method == 'shourcut':
        config['metadata']['training_flow_steps'] = config['agent']['flow_steps']
    config['agent']['target_learning']=target_options(config['agent'])
    if not config['strict_offline']:raise ValueError('All active baselines require strictly offline training.')
    if goal_conditioned:
        if config['agent'].get('h',1)!=1 or config['agent'].get('horizon_length',1)!=1:
            raise ValueError('Common goal port requires horizon1; longer sequences need a separate shared-goal sequence adapter')
        if config['protocol'].get('sampling')!='common_uniform_eligible_transition_or_sequence_start':
            raise ValueError('Common goal port requires the shared one-transition sampler')
    # Mirrored harness fields must agree after overrides.
    for top,nested in (('steps','training_steps'),('batch_size','batch_size'),('eval_episodes','eval_episodes'),('eval_interval','eval_interval'),('evaluation_seed','evaluation_seed')):
        if overrides and top in overrides:
            config['protocol'][nested]=config[top]
            key='protocol.'+nested;provenance[key]=dict(parameter=key,value=config[top],source='explicit resolved experiment override',source_commit=None,source_key=top,priority=1000,reason='Linked protocol value derived from explicit harness override')
        elif overrides and nested in overrides.get('protocol',{}):
            config[top]=config['protocol'][nested]
            provenance[top]=dict(parameter=top,value=config[top],source='explicit resolved experiment override',source_commit=None,source_key='protocol.'+nested,priority=1000,reason='Linked harness value derived from explicit protocol override')
    if expected_native is not None:
        expected=flatten(expected_native);actual=flatten(native_scientific_configuration(config))
        config['native_expected_hash']=config_hash(expected_native)
        config['native_protocol_overrides']=[dict(parameter=key,expected=expected.get(key),actual=actual.get(key),
                                                expected_present=key in expected,actual_present=key in actual)
                                             for key in sorted(expected.keys()|actual.keys())
                                             if key not in expected or key not in actual or expected[key]!=actual[key]]
        config['native_source_protocol_unchanged']=not config['native_protocol_overrides']
        for key in ('native_expected_hash','native_protocol_overrides','native_source_protocol_unchanged'):
            provenance[key]=dict(parameter=key,value=config[key],source='doublemdp/experiments/configuration.py',source_commit=None,
                                 source_key=key,priority=2000,reason='Immutable source profile captured before explicit experiment overrides')
    for key,value in flatten(config).items():
        if key not in provenance:provenance[key]=dict(parameter=key,value=value,source='resolved linked protocol',source_commit=None,source_key=key,priority=1000,reason='Derived from explicit linked configuration')
        provenance[key]['value']=value
    return dict(config=config,provenance=[provenance[k] for k in sorted(flatten(config))],config_hash=config_hash(config),condition_hash=condition_hash(config))
