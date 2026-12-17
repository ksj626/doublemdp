"""One numeric-data training/checkpoint loop for strictly offline methods."""
from __future__ import annotations
import argparse
import copy
import json
import os
import random
import resource
import signal
import sys
import time
from pathlib import Path
import numpy as np
from doublemdp.data import OfflineDataset
from doublemdp.logging import Logger, save_checkpoint, load_checkpoint, write_json
from doublemdp.registry import METHODS, PROTOCOLS, RQL_METHODS, backend, create, agent_class, method_spec, resolved_agent_config
from doublemdp.sampling import transition_batch, chunk_batch, rql_native_batch, rql_transition_batch


from .validation import validate_config


def source_variant(config):
    return config.get('source_variant') or ('advanced' if config.get('source_profile') == 'advanced' else None)


def archive_config(output, config):
    """Keep the original bytes of every resolved configuration revision."""
    from doublemdp.experiments.configuration import config_hash
    path=Path(output)/'configurations'/f'{config_hash(config)}.json'
    if path.exists():
        if config_hash(json.loads(path.read_text()))!=config_hash(config):
            raise ValueError(f'Immutable configuration archive changed: {path}')
    else:write_json(path,config)
    return path


def example(dataset):
    # Goal-conditioned sources may draw goals during read(). Creation/restore
    # examples must not advance the training sampler or its access counters.
    state = copy.deepcopy(dataset.state_dict())
    try:return dataset.read(np.array([0], dtype=np.int64))
    finally:dataset.load_state_dict(state)


def create_agent(config, dataset):
    batch = example(dataset)
    cfg = copy.deepcopy(config.get('agent', {}))
    if config['method'] in RQL_METHODS: cfg['batch_size'] = config['batch_size']
    if config['method'] == 'bdpo':
        from doublemdp.agents.diffusion.bdpo.agent import default_config
        from doublemdp.registry import merge_config
        defaults = default_config(cfg.pop('config_profile', 'toy_official_code')) if 'diffusion' not in cfg else {}
        cfg = merge_config(defaults, cfg)
    chunk = config.get('action_chunk_port')
    if chunk:
        from doublemdp.agents.common.chunk import ChunkAgent
        h = int(chunk['horizon']); dim = batch['actions'].shape[-1]
        actions = np.zeros((len(batch['actions']), h * dim), np.float32)
        base = create(config['method'], config['seed'], batch['observations'], actions, cfg, source_variant(config))
        return ChunkAgent(base, config['method'], h, dim, chunk['primitive_discount'], source_variant(config))
    return create(config['method'], config['seed'], batch['observations'], batch['actions'], cfg, source_variant(config))


def serialize_agent(agent, method):
    if getattr(agent, 'chunk_port', False): return agent.snapshot()
    if getattr(agent, 'image_port', False): return agent.state_dict()
    if method in RQL_METHODS:
        import jax
        return {'config': dict(agent.config), 'state': jax.device_get(agent.state_dict())}
    return agent.state_dict()


def restore_agent(state, method, dataset):
    if state.get('chunk_port'):
        from doublemdp.agents.common.chunk import ChunkAgent
        return ChunkAgent.restore(state, dataset)
    if state.get('image_port'):
        from doublemdp.agents.common.images import image_agent_class
        return image_agent_class(method).from_state_dict(state)
    if method in RQL_METHODS:
        batch = example(dataset)
        agent = agent_class(method).create(0, batch['observations'], batch['actions'], state['config'])
        return agent.restore_state_dict(state['state'])
    variant = 'advanced' if state.get('method') == 'qflow_advanced' else None
    return agent_class(method, variant).from_state_dict(state)


def load_source(config):
    """Freeze all simulator-dependent preprocessing before returning numeric data."""
    if config.get('data', {}).get('id', '').startswith(('ogbench:', 'd4rl:', 'robomimic:')):
        from doublemdp.benchmarks import load
        options = dict(config.get('data_options', {})); options.setdefault('seed', config['seed'])
        if config['data']['id'].startswith('robomimic:') and config['data'].get('action_bounds') is not None:
            options.setdefault('action_bounds',config['data']['action_bounds'])
        required_version = config.get('benchmark_protocol', {}).get('ogbench_version') or config.get('protocol', {}).get('benchmark_version')
        if config['data']['id'].startswith('ogbench:') and required_version:
            options.setdefault('protocol_version', required_version)
        dataset = load(config['data']['id'], path=config['dataset'], **options)
        return dataset, None, None
    if config.get('shard_manifest'):
        from doublemdp.experiments.preprocessing import load_legacy_sharded_source
        return load_legacy_sharded_source(config), None, None
    if config.get('dataset'):
        return OfflineDataset.load(config['dataset'], seed=config['seed'], reward=config.get('reward', 'sparse')), None, None
    from doublemdp.envs import load_ogbench
    env, dataset = load_ogbench(config['env'], config['dataset_dir'], seed=config['seed'], sparse=config.get('sparse', False))
    return dataset, env, None


def sample_batch(dataset, config, agent):
    common = config.get('profile') == 'controlled_comparison' or config.get('protocol', {}).get('sampling', '').startswith('common_uniform')
    method = config['method']; size = config['batch_size']
    if getattr(agent, 'chunk_port', False): return agent.sample_batch(dataset, size)
    if method=='bdpo' and config.get('protocol',{}).get('source_loop'):
        from doublemdp.agents.diffusion.bdpo.schedule import consume_statistics_batch
        consume_statistics_batch(dataset,agent,config['protocol']['source_loop'],size)
    requirements = agent.batch_requirements() if hasattr(agent,'batch_requirements') else None
    if requirements is not None:
        return {name:transition_batch(dataset,count,common=common) if count else None for name,count in requirements.items()}
    if method in RQL_METHODS:
        if common:
            if int(agent.config['h']) != 1: raise ValueError('Common RQL transition comparison requires h=1')
            return rql_transition_batch(transition_batch(dataset, size, common=True))
        return rql_native_batch(dataset, size, int(agent.config['h']))
    spec = method_spec(method)
    kind = spec.get('variants', {}).get(source_variant(config), {}).get('batch_kind', spec['batch_kind'])
    if kind == 'qam_sequence':
        return chunk_batch(dataset, size, int(agent.config['horizon_length']), float(agent.config['discount']), common=common)
    return transition_batch(dataset, size, common=common or kind == 'transition_with_next_action')


def synchronize(metrics, method):
    if backend(method) == 'jax':
        import jax
        return jax.device_get(jax.block_until_ready(metrics))
    return metrics


def devices(method):
    if backend(method) == 'jax':
        import jax
        return [str(d) for d in jax.devices()]
    import torch
    return [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] or ['cpu']


def memory_stats(method):
    stats = {'peak_host_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}
    if backend(method) == 'jax':
        import jax
        stats.update(jax.devices()[0].memory_stats() or {})
    else:
        import torch
        if torch.cuda.is_available(): stats['peak_device_allocated_bytes'] = torch.cuda.max_memory_allocated()
    return stats


def empty_accounting():
    return dict(outer_updates=0, actor_updates=0, critic_updates=0, value_updates=0, behavior_updates=0,
                sampled_transitions=0, source_rows_read=0, sampled_starts=0, positive_reward_starts=0, terminal_starts=0,
                training_environment_interactions=0)


def account_update(counts, method, agent, batch, metrics, before):
    counts['outer_updates'] += 1
    critic_steps = int(metrics.get('target_learning/critic_steps', metrics.get('target/critic_steps', 1)))
    inner_steps = int(metrics.get('target_learning/inner_value_steps', metrics.get('target/inner_value_steps', critic_steps)))
    if method in RQL_METHODS:
        rewards, masks = batch['rewards'][0], batch['masks'][0]
        counts['actor_updates'] += 1; counts['value_updates'] += critic_steps
        transitions = len(rewards) * int(agent.config['h'])
    else:
        if 'actor' in batch:
            parts=[part for part in batch.values() if part is not None]
            rewards=np.concatenate([part['rewards'] for part in parts]);masks=np.concatenate([part['masks'] for part in parts])
        else:rewards = np.asarray(batch['rewards']); masks = np.asarray(batch['masks'])
        transitions = int(rewards.size)
        if rewards.ndim == 2: rewards, masks = rewards[:, 0], masks[:, 0]
        if hasattr(agent, 'counters'):
            for key in ('actor_updates', 'critic_updates', 'value_updates', 'behavior_updates'):
                counts[key] += agent.counters.get(key, 0) - before.get(key, 0)
        elif method == 'bdpo':
            # Count the actual executed source branches, including behavior-only pretraining.
            native = getattr(agent, 'native', agent)
            if native._n_pretraining_steps > before.get('pretraining', 0): counts['behavior_updates'] += 1
            if native._n_training_steps > before.get('training', 0):
                counts['critic_updates'] += critic_steps
                counts['value_updates'] += inner_steps
                index = native._n_training_steps - 1
                if index >= native.warmup_steps and index % native.cfg.critic.update_ratio == 0:
                    counts['actor_updates'] += 1; counts['behavior_updates'] += 1
        else:
            counts['critic_updates'] += critic_steps
            counts['value_updates'] += inner_steps * int(method in ('ifql', 'qflow', 'fm_dmd', 'local_dmd', 'paired_dmd',
                                                                    'direct_qflow_dmd', 'fake_dmd'))
            # DMD kernels report phase-dependent behavior/actor steps themselves.
            counts['behavior_updates'] += int(metrics.get('accounting/behavior_updates',
                                                          method in ('fql', 'ifql', 'qam', 'fbrac', 'fin', 'shourcut', 'mvp')))
            counts['actor_updates'] += int(metrics.get('accounting/actor_updates', method != 'ifql'))
    if getattr(agent, 'chunk_port', False):
        parts = [part for part in batch.values() if part is not None] if 'actor' in batch else [batch]
        transitions = sum(int(np.sum(part['_chunk_steps'])) for part in parts)
    counts['sampled_transitions'] += transitions
    counts['sampled_starts'] += len(rewards)
    counts['positive_reward_starts'] += int(np.count_nonzero(np.asarray(rewards) > 0))
    counts['terminal_starts'] += int(np.count_nonzero(np.asarray(masks) == 0))


def _run(config, resume=None):
    validate_config(config)
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
    from doublemdp.evaluate import evaluate_agent
    from doublemdp.experiments.configuration import config_hash, condition_hash
    from doublemdp.experiments.selection import SelectionTracker, policy_for_request
    from doublemdp.experiments.code_identity import snapshot_code, current_identity
    from doublemdp.data import file_sha256
    config = copy.deepcopy(config)
    config.setdefault('seed', 0); config.setdefault('batch_size', 256)
    config.setdefault('eval_interval', config.get('protocol',{}).get('eval_interval',1000))
    selection = SelectionTracker(config)
    output = Path(config['output']).resolve(); output.mkdir(parents=True, exist_ok=True)
    if (output / 'checkpoint.pkl').exists() and not resume:
        raise FileExistsError('Run already contains a checkpoint; use --resume or a new output path')
    if resume:
        initial_path=output/'code_identity.start.json'
        code_start=json.loads(initial_path.read_text()) if initial_path.exists() else None
        observed=current_identity();write_json(output/'code_identity.resume.json',observed)
        if code_start and observed['tree_hash']!=code_start['tree_hash'] and config.get('profile') in PROTOCOLS:
            raise ValueError('Active source changed since the immutable run snapshot; use the archived source or a separately identified experiment revision')
    else:code_start=snapshot_code(output)
    code_changed=None
    random.seed(config['seed']); np.random.seed(config['seed'])
    dataset, env, shard = load_source(config)
    if hasattr(dataset,'freeze_preprocessing'):dataset.freeze_preprocessing()
    if (config.get('profile') in PROTOCOLS or 'preprocessing_profile' in config
            or config.get('dataset_subset', {}).get('percent', 100) < 100):
        from doublemdp.experiments.preprocessing import PreparedSource,prepare_source
        if not isinstance(dataset,PreparedSource):dataset = prepare_source(dataset, config)
    if getattr(dataset, 'dataset_indices', None) is not None:
        from doublemdp.experiments.dataset_size import save_selection
        save_selection(dataset, output)
    dataset.sequence_adapter = config.get('rql_sequence_adapter', 'official')
    if config.get('reward') == 'dense':
        cfg = config.get('agent', {})
        gamma = cfg.get('discount', cfg.get('gamma', cfg.get('critic', {}).get('discount', .99)))
        if dataset.metadata.get('gamma') != gamma: raise ValueError('Dense-shaping dataset gamma must equal the agent environment discount')
    step, elapsed_before, counts = 0, 0., empty_accounting()
    if resume:
        checkpoint = load_checkpoint(resume); previous = checkpoint['config']
        archive_config(output,previous)
        recorded_interactions = [checkpoint.get('online_interactions',0),checkpoint.get('online_training_interactions',0),
            checkpoint.get('accounting',{}).get('training_environment_interactions',0),
            checkpoint.get('agent',{}).get('counters',{}).get('training_environment_interactions',0)]
        if previous.get('strict_offline',True) is not True or any(float(value)!=0 for value in recorded_interactions):
            raise ValueError('Cannot resume a checkpoint containing online training interactions in the strict-offline harness')
        mutable = {'steps', 'output', 'log_interval', 'save_interval', 'keep_checkpoints'}
        # Legacy checkpoints predate protocol/hash fields; preserve their strict field validation.
        keys = set(previous) | set(config) if checkpoint.get('format', 1) >= 2 else (
            'method', 'seed', 'env', 'reward', 'profile', 'agent', 'batch_size', 'sparse', 'rql_sequence_adapter')
        for key in keys:
            if key not in mutable and previous.get(key) != config.get(key): raise ValueError(f'Cannot change {key} when resuming')
        if shard:
            shard.load_state_dict(checkpoint['sampler']); dataset = shard.dataset
        else: dataset.load_state_dict(checkpoint['sampler'])
        agent = restore_agent(checkpoint['agent'], config['method'], dataset)
        step, elapsed_before = checkpoint['step'], checkpoint['elapsed_seconds']
        counts.update(checkpoint.get('accounting', {}))
        if 'selection' in checkpoint:selection.load_state_dict(checkpoint['selection'])
        else:selection.last_step = step  # Older checkpoints cannot invent historical selection evidence.
        if step > config['steps']: raise ValueError('Requested training budget is below the restored checkpoint step')
        np.random.set_state(checkpoint['numpy_rng']); random.setstate(checkpoint['python_rng'])
    else: agent = create_agent(config, dataset)
    fac_preparation = None
    if config['method'] == 'fac':
        from .fac import FACPreparation
        fac_preparation = FACPreparation(output, dataset, agent, config,
            checkpoint.get('fac_preparation') if resume else None)
    identity = dict(config_hash=config_hash(config), condition_hash=condition_hash(config),
                    dataset_identity=getattr(dataset, 'digest', getattr(dataset, 'identity', None)))
    write_json(output/'config.json', config)
    config_archive=archive_config(output,config)
    write_json(output/'identity.json', identity)
    write_json(output/'dataset.json', dataset.metadata | {'arrays_sha256':identity['dataset_identity'], 'count':len(dataset), 'rql_sequence_adapter':dataset.sequence_adapter})
    write_json(output/'runtime.json', {'pid':os.getpid(), 'devices':devices(config['method']), 'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'), 'strict_offline':True,
        'interpreter':sys.executable,'python':sys.version,'code_tree_hash':code_start['tree_hash'] if code_start else None,
        'git_head':code_start['git_head'] if code_start else None,'initial_code_snapshot_available':code_start is not None,
        'data_read_cache':getattr(getattr(dataset,'source',dataset),'read_cache',None)})
    logger = Logger(output,context={'config_hash':identity['config_hash']}); interrupted = False; failure = None
    diagnostic_options = config.get('diagnostics', {})
    bellman_probe = None
    from doublemdp.evaluation.bellman import NO_ACTION_VALUE
    if config['method'] not in NO_ACTION_VALUE and diagnostic_options.get('enabled', True):
        from doublemdp.evaluation.bellman import BellmanProbe
        bellman_probe = BellmanProbe(output, dataset, agent, config)
    diagnostic_interval = int(diagnostic_options.get('interval') or config['eval_interval'])
    if diagnostic_interval < 1:
        raise ValueError('diagnostics.interval must be positive')
    def stop(signum, frame):
        nonlocal interrupted
        interrupted = True
    previous_handlers = {sig:signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    for sig in previous_handlers: signal.signal(sig, stop)
    started = time.perf_counter(); window_start = started; window_steps = 0; compile_seconds = None
    def status():
        recorded={(row['step'],row['candidate_count']) for row in selection.records}
        pending=not config.get('skip_evaluation',False) and any((step,r['candidate_count']) not in recorded for r in selection.evaluation_requests(step))
        prepared = fac_preparation is None or fac_preparation.ready
        finished=(step>=config['steps'] or selection.should_stop) and not pending and prepared
        return dict(status='failed' if failure else 'complete' if finished else 'paused' if interrupted else 'running',
                    step=step,total_steps=config['steps'],elapsed_seconds=elapsed_before+time.perf_counter()-started,pid=os.getpid(),
                    online_interactions=0,compile_first_update_seconds=compile_seconds,device_memory_stats=memory_stats(config['method']),
                    accounting=counts,identity=identity,error=failure,native_early_stop=selection.should_stop,
                    initial_code_snapshot_available=code_start is not None,code_changed_during_run=code_changed,
                    evaluation_pending=pending,training_budget_complete=step>=config['steps'] and prepared,
                    preparation=None if fac_preparation is None else fac_preparation.state_dict())
    def checkpoint_now():
        current = status()
        save_checkpoint(output/'checkpoint.pkl', {'format':2, 'config':config, 'step':step,
            'agent':serialize_agent(agent, config['method']), 'sampler':shard.state_dict() if shard else dataset.state_dict(),
            'numpy_rng':np.random.get_state(), 'python_rng':random.getstate(), 'elapsed_seconds':current['elapsed_seconds'],
            'online_interactions':0,'accounting':counts,'identity':identity,'selection':selection.state_dict(),
            **({'fac_preparation':fac_preparation.state_dict()} if fac_preparation is not None else {})})
        if config.get('keep_checkpoints', True) and (fac_preparation is None or fac_preparation.ready):
            snapshot = output/f'checkpoint_{step:09d}.pkl'
            if not snapshot.exists(): os.link(output/'checkpoint.pkl', snapshot)
        write_json(output/'status.json', current)
    def perform_evaluations():
        """Durable evaluation journal: retry a crash before the next update.

        A completed candidate is journaled before selection state is advanced.
        Replaying that journal cannot draw a second episode or pick a new score.
        """
        if config.get('skip_evaluation',False):return
        requests=selection.evaluation_requests(step)
        initial_legacy=step==1 and config.get('profile') in ('official_code','paper_budget')
        if not requests and not initial_legacy:return
        actual=requests or [dict(candidate_count=None,config_overrides={})]
        for request in actual:
            count=request['candidate_count']
            if any(row['step']==step and row['candidate_count']==count for row in selection.records):continue
            tag='native' if count is None else str(count)
            journal=output/'evaluation_records'/f'step_{step:09d}_candidate_{tag}.json'
            snapshot=output/f'checkpoint_{step:09d}.pkl'
            if not snapshot.exists():
                checkpoint_now();os.link(output/'checkpoint.pkl',snapshot) if not snapshot.exists() else None
            checkpoint_identity=file_sha256(snapshot)
            if journal.exists():
                record=json.loads(journal.read_text())
                if record['selection_identity']!=selection.identity or record['checkpoint_sha256']!=checkpoint_identity:
                    raise ValueError('Evaluation journal belongs to a different protocol or checkpoint')
                result=record['metrics'];episodes=record['episodes']
            else:
                eval_config=dict(config,**request['config_overrides'])
                eval_config.update(checkpoint_reference=str(snapshot),config_reference=str(config_archive))
                existing=sorted((Path(eval_config['output'])/'evaluation').glob(f'step_{step:09d}*'))
                if existing:
                    archived=Path(eval_config['output'])/'evaluation'/'attempts'/f'{step:09d}_{time.time_ns()}'
                    archived.mkdir(parents=True)
                    for artifact in existing:artifact.rename(archived/artifact.name)
                    write_json(archived/'attempt.json',{'reason':'retry without committed evaluation journal','step':step,
                               'original_paths':[str(p) for p in existing],'checkpoint_sha256':checkpoint_identity})
                spatial_data = {'dataset': dataset} if eval_config.get('data', {}).get('id', '').startswith('ogbench:pointmaze-') else {}
                result=evaluate_agent(policy_for_request(agent,request),eval_config,dataset.metadata,step=step,env=env,**spatial_data)
                episodes=eval_config.get('eval_episodes',100)
                record=dict(step=step,candidate_count=count,selection_identity=selection.identity,
                            checkpoint_sha256=checkpoint_identity,episodes=episodes,metrics=result,
                            completed_at=time.time())
                write_json(journal,record)
            # The journal is the commit point. A crash after it must also repair
            # the derived summary/log without drawing another evaluation episode.
            scalar={k:v for k,v in result.items() if isinstance(v,(int,float,np.number))}
            if count is not None:scalar['evaluation_candidate_count']=count
            logged=any(row.get('phase')=='evaluation' and row.get('step')==step
                       and row.get('evaluation_candidate_count')==count
                       for row in (json.loads(line) for line in logger.path.read_text().splitlines())) if logger.path.exists() else False
            if not logged:
                logger.log(step,scalar,phase='evaluation',recorded_time=record.get('completed_at',journal.stat().st_mtime))
                print(json.dumps({'step':step,**scalar}),flush=True)
            suffix='' if count is None else f'_candidate{count}'
            write_json(output/f'evaluation_{step}{suffix}.json',result)
            if requests:selection.record_evaluation(step,result,count,episodes,checkpoint_identity)
            checkpoint_now()
    def perform_diagnostics():
        if fac_preparation is not None and not fac_preparation.ready:
            return
        if bellman_probe is None or not (step == 1 or step == config['steps'] or step % diagnostic_interval == 0):
            return
        if logger.path.exists() and any(row.get('phase') == 'diagnostic' and row.get('step') == step
                for row in map(json.loads, logger.path.read_text().splitlines())):
            return
        logger.log(step, bellman_probe.measure(agent), phase='diagnostic')
        return True
    try:
        write_json(output/'status.json', status())
        # FAC's behavior proxy is fitted separately, frozen, and evaluated on
        # every offline row before the first actor-critic optimizer step.
        while fac_preparation is not None and not fac_preparation.ready and not interrupted:
            phase = fac_preparation.phase
            reads_before = getattr(dataset, 'samples_read', 0)
            agent, prep_metrics, prep_batch = fac_preparation.advance(agent)
            prep_metrics = synchronize(prep_metrics, config['method'])
            if not all(np.isfinite(np.asarray(value)).all() for value in prep_metrics.values()):
                raise FloatingPointError('Nonfinite FAC preparation metrics')
            counts['source_rows_read'] += getattr(dataset, 'samples_read', reads_before)-reads_before
            if prep_batch is not None:
                counts['behavior_updates'] += 1
                counts['pretraining_updates'] = counts.get('pretraining_updates', 0) + 1
                counts['sampled_transitions'] += int(np.sum(prep_batch['_chunk_steps'])) if '_chunk_steps' in prep_batch else len(prep_batch['actions'])
                counts['sampled_starts'] += len(prep_batch['actions'])
            count = counts.get('pretraining_updates', 0)
            phase_changed = phase != fac_preparation.phase
            if prep_batch is None or count == 1 or count % config.get('log_interval', 1000) == 0:
                logger.log(step, {**prep_metrics, **counts}, phase='pretraining' if prep_batch is not None else 'density_cache')
            if prep_batch is None or count == 1 or phase_changed or count % config.get('save_interval', 1000) == 0:
                checkpoint_now()
        if fac_preparation is not None and fac_preparation.ready:
            window_start, window_steps = time.perf_counter(), 0
        # Pre-evaluation snapshots and interrupted final-budget evaluations
        # must be recovered even when no optimizer iteration remains.
        if (resume or selection.evaluation_requests(0)) and (fac_preparation is None or fac_preparation.ready):perform_evaluations()
        if resume:perform_diagnostics()
        while step < config['steps'] and not interrupted and not selection.should_stop:
            next_step = step + 1
            if shard: shard.prepare_step(next_step); dataset = shard.dataset
            elif hasattr(dataset, 'prepare_step'): dataset.prepare_step(next_step)
            reads_before = getattr(dataset,'samples_read',0)
            batch = fac_preparation.sample_batch() if fac_preparation is not None else sample_batch(dataset, config, agent)
            counts['source_rows_read'] += getattr(dataset,'samples_read',reads_before)-reads_before
            native = getattr(agent, 'native', agent)
            before = dict(getattr(agent, 'counters', {}))
            if config['method'] == 'bdpo': before.update(pretraining=native._n_pretraining_steps,training=native._n_training_steps)
            update_start = time.perf_counter(); agent, metrics = agent.update(batch)
            metrics = synchronize(metrics, config['method'])
            # A failed numerical update is never labeled a successful completed checkpoint.
            if not all(np.isfinite(np.asarray(value)).all() for value in metrics.values()): raise FloatingPointError('Nonfinite update metrics')
            step = next_step; account_update(counts,config['method'],agent,batch,metrics,before); window_steps += 1
            selection.record_update(step, metrics)
            if 2 <= step <= 11: logger.log(step, {'synchronized_update_seconds':time.perf_counter()-update_start}, phase='profile')
            if compile_seconds is None:
                compile_seconds = time.perf_counter()-update_start
                logger.log(step, {'first_update_seconds':compile_seconds}, phase='runtime')
            if step % config.get('log_interval', 100) == 0 or step == config['steps']:
                logger.log(step, {**metrics, **counts, 'synchronized_window_seconds_per_update':(time.perf_counter()-window_start)/max(window_steps,1), 'online_interactions':0})
                window_start, window_steps = time.perf_counter(), 0
            requests = selection.evaluation_requests(step)
            initial_legacy = step == 1 and config.get('profile') in ('official_code','paper_budget')
            evaluate = not config.get('skip_evaluation', False) and (bool(requests) or initial_legacy)
            if evaluate or step % config.get('save_interval',1000) == 0 or step == config['steps']: checkpoint_now()
            if evaluate:
                perform_evaluations()
                window_start,window_steps=time.perf_counter(),0
            if perform_diagnostics():
                window_start, window_steps = time.perf_counter(), 0
        if hasattr(dataset,'verify_immutable'): dataset.verify_immutable()
        code_end=current_identity();write_json(output/'code_identity.end.json',code_end)
        code_changed=code_end['tree_hash']!=code_start['tree_hash'] if code_start else None
        selection.finalize(output,step)
        checkpoint_now(); logger.export_csv()
        return output
    except BaseException as error:
        failure = repr(error); write_json(output/'status.json',status()); logger.export_csv(); raise
    finally:
        for sig,handler in previous_handlers.items(): signal.signal(sig,handler)
        if env is not None: env.close()
        if hasattr(dataset,'close'): dataset.close()


def run(config,resume=None):
    """Preserve failed initialization/configuration attempts as actual evidence."""
    output=Path(config['output']).resolve() if config.get('output') else None
    fresh=output is not None and not (output/'config.json').exists() and not (output/'checkpoint.pkl').exists()
    if fresh:write_json(output/'config.json',config)
    try:return _run(config,resume)
    except BaseException as error:
        if output is not None:
            write_json(output/'failed_attempts'/f'{time.time_ns()}.json',{'config':config,'resume':str(resume) if resume else None,'error':repr(error)})
            if fresh and not (output/'status.json').exists():
                write_json(output/'status.json',{'status':'failed','step':0,'total_steps':config.get('steps'),
                    'elapsed_seconds':0.,'online_interactions':0,'error':repr(error),'phase':'initialization'})
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config'); parser.add_argument('--resume',nargs='?',const='auto')
    parser.add_argument('--method',choices=METHODS)
    for field in ('dataset','dataset-dir','shard-manifest','env','profile','output','reward','source-variant'):
        parser.add_argument('--'+field)
    for field in ('steps','seed','batch-size','eval-interval','eval-episodes','save-interval'):
        parser.add_argument('--'+field,type=int)
    args=parser.parse_args();config=json.loads(Path(args.config).read_text()) if args.config else {}
    config.update({k:v for k,v in vars(args).items() if v is not None and k not in ('config','resume')})
    config.setdefault('method','rql');config.setdefault('strict_offline',True);config.setdefault('steps',10000)
    config.setdefault('profile','toy_diagnostic')
    config.setdefault('dataset_dir',str(Path.home()/'doublemdp_outputs/datasets/ogbench'))
    config.setdefault('output',str(Path.home()/'doublemdp_outputs/runs'/f"{config['method']}_{int(time.time())}"))
    resume=str(Path(config['output'])/'checkpoint.pkl') if args.resume=='auto' else args.resume
    run(config,resume)


if __name__=='__main__':main()
