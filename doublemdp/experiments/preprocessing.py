"""Frozen numeric source transforms and checkpointable native scan samplers.

Only offline training data are read. Evaluation receives fitted constants through
metadata; neither an environment nor a reward callback is retained. Unknown
source-required transforms fail before an optimizer can claim a native run.
"""
from copy import deepcopy
import hashlib
import numpy as np
from doublemdp.benchmarks.common import digest, h5_take, policy_observation


class PendingPreprocessing(ValueError):
    pass


def _identity(source):return getattr(source,'identity',getattr(source,'digest',digest(source.metadata)))
def _stateless_reads(source):
    return deepcopy(source.state_dict()) if hasattr(source,'state_dict') else None


class ActivePreparedView:
    """Active shard's local sequence indices mapped into the frozen global source."""
    def __init__(self,parent):
        self.parent=parent;self.source=parent.source.active_source
        self.offset=int(parent.source.offsets[parent.source.active_index]);self.rng=parent.rng
        self.episode_starts=self.source.episode_starts;self.episode_ends=self.source.episode_ends
    def __len__(self):return len(self.source)
    def read(self,indices):return self.parent.read(np.asarray(indices,dtype=np.int64)+self.offset)
    def sample(self,size):return self.read(self.rng.randint(len(self),size=size))


class PreparedSource:
    def __init__(self,source,config):
        self.source,self.config=source,deepcopy(config)
        self.metadata=deepcopy(source.metadata);self.method=config['method'];self.protocol=config.get('protocol',{})
        self.native=config.get('profile')=='native_reproduction';self.rng=source.rng
        self.samples_read=0;self.position=0;self.order=None;self.subset=None;self.native_indices=None
        self.dataset_indices=None
        self.reward=self.protocol.get('reward_preprocessing','none') or 'none'
        self.clip=self.protocol.get('action_clip_epsilon')
        action_norm=self.protocol.get('action_normalization','none')
        if 'clipped to[-1+1e-5,1-1e-5]' in str(action_norm):self.clip=1e-5
        elif action_norm not in (None,False,'none','identity'):
            raise PendingPreprocessing(f'Unimplemented required action normalization: {action_norm}')
        self.obs_stats=None;self.reward_stats={};self.scan=None
        sampling=self.protocol.get('sampling','')
        if self.native and ('source_scan' in sampling or 'source scan' in sampling):
            if self.method not in ('bdpo','dac'):raise PendingPreprocessing(f'Unknown native scan semantics: {self.method}')
            self.scan=self.method
        self._validate_requirements()
        # Original D4RL loaders use raw i+1, even if a HDF5 writer also stored
        # explicit next_observations. Preserve those values, with explicit validity.
        if self.native and self.metadata.get('benchmark')=='d4rl' and self.method in ('iql','rebrac','dac','idql','diffusion_ql','bdpo','fac'):
            if not all(hasattr(source,key) for key in ('file','source_terminal','source_timeout','_obs')):
                raise PendingPreprocessing('Native D4RL processing requires the immutable raw HDF5 source')
            if self.method=='bdpo' and 'timeouts' not in source.file:
                raise PendingPreprocessing('Native BDPO fallback timeout counter differs from legacy_qlearning; a source-specific raw timeout adapter is required for files without timeouts')
            keep=~source.source_timeout.copy()
            if self.method=='bdpo':keep|=source.source_terminal
            keep[-1]=False;self.native_indices=np.flatnonzero(keep)
            episode=np.cumsum(np.r_[False,(source.source_terminal|source.source_timeout)[:-1]])[self.native_indices]
            self.episode_ends=np.flatnonzero(np.r_[episode[1:]!=episode[:-1],True]);self.episode_starts=np.r_[0,self.episode_ends[:-1]+1]
            self.metadata['native_successor_rule']='raw i+1; source true-terminal values retained with bootstrap mask zero'
        else:
            self.episode_starts=getattr(source,'episode_starts',None);self.episode_ends=getattr(source,'episode_ends',None)
        saved=_stateless_reads(source)
        try:
            self._select_dataset()
            self._fit()
        finally:
            if saved is not None:source.load_state_dict(saved)
            if (self.dataset_indices is not None and saved is not None
                    and 'active_index' in saved and saved['active_index'] is None):
                source.close();source.active=None;source.active_index=None
        fraction=float(self.protocol.get('training_fraction',1.))
        if fraction!=1.:
            if self.method!='idql' or not self.native or fraction!=.95:raise PendingPreprocessing('Only the audited IDQL current-code95/5 row split is implemented')
            split_seed=int(self.protocol.get('split_seed',20261102));indices=np.arange(self._base_length())
            np.random.RandomState(split_seed).shuffle(indices);self.subset=indices[:int(len(indices)*fraction)]
            self.metadata['training_split']=dict(fraction=fraction,seed=split_seed,selection='fixed source random row split after source reward normalization',indices_sha256=hashlib.sha256(self.subset.tobytes()).hexdigest(),validation_rows=len(indices)-len(self.subset))
            self.episode_starts=self.episode_ends=None
        if self.scan:
            self.order=np.arange(len(self));self.rng.shuffle(self.order)
        self.metadata.update(prepared_profile=config.get('profile'),reward_preprocessing=dict(name=self.reward,**self.reward_stats),action_clip_epsilon=self.clip,native_scan_semantics=self.scan,transitions=len(self),sampler_rng='private NumPy RandomState; source distribution and scan ordering retained, global training/evaluation RNG coupling isolated')
        if self.obs_stats:self.metadata['observation_normalization']=deepcopy(self.obs_stats)
        self.metadata['preprocessing_fit_scope']='immutable offline training source; native IDQL normalization precedes source95/5 split' if self.method=='idql' and self.native else 'training source only'
        self.identity=digest(dict(source=_identity(source),metadata=self.metadata));self.digest=self.identity

    def _validate_requirements(self):
        required=self.protocol.get('benchmark_version') if self.native else None
        actual=self.metadata.get('version',self.metadata.get('release'))
        if required and actual!=required:raise PendingPreprocessing(f'Native benchmark release {required} required; loaded {actual}; separate source adapter required')
        scheduler=self.protocol.get('status','resolved')
        if self.native and ('pending' in scheduler or 'not_integrated' in scheduler):raise PendingPreprocessing(scheduler)
        if self.metadata.get('split') not in (None,'train'):raise ValueError('Training preprocessing cannot fit validation/evaluation data')

    def _select_dataset(self):
        from .dataset_size import options, select_trajectories
        settings=options(self.config)
        if settings['percent']==100:
            return
        if str(self.metadata.get('protocol', self.config.get('data', {}).get('protocol', ''))).startswith('goal_conditioned'):
            raise ValueError('Dataset subsampling currently requires fixed rewards; use an OGBench singletask task, not dynamically sampled goals')
        if self.native and getattr(self.source, 'sampling_schedule', None)=='source_cyclic':
            raise ValueError('Dataset subsampling with native cyclic shards is unsupported; use controlled_comparison global sampling')
        if self.episode_ends is None and hasattr(self.source, 'offsets'):
            ends=[]
            for i, offset in enumerate(self.source.offsets[:-1]):
                ends.append(np.asarray(self.source._open(i).episode_ends)+offset)
            self.episode_ends=np.concatenate(ends)
            self.episode_starts=np.r_[0,self.episode_ends[:-1]+1]
        if self.episode_ends is None:
            raise ValueError('Dataset subsampling requires recorded episode boundaries')
        indices, selected, scores, ends, record=select_trajectories(
            self.episode_starts,self.episode_ends,self._raw,settings)
        record['source_identity']=_identity(self.source)
        self.dataset_indices=indices
        self.selected_trajectories,self.selected_scores=selected,scores
        self.episode_ends=ends;self.episode_starts=np.r_[0,ends[:-1]+1]
        self.metadata['dataset_subset']=record

    def _base_length(self):
        if self.dataset_indices is not None:return len(self.dataset_indices)
        return len(self.native_indices) if self.native_indices is not None else len(self.source)
    def __len__(self):return len(self.subset) if self.subset is not None else self._base_length()
    @property
    def active_source(self):
        if self.dataset_indices is None and self.native and hasattr(self.source,'offsets') and hasattr(self.source,'active_source'):return ActivePreparedView(self)
        return self

    def _raw(self,indices):
        indices=np.asarray(indices,dtype=np.int64).reshape(-1)
        if self.subset is not None:indices=self.subset[indices]
        local_indices=indices
        if self.dataset_indices is not None:indices=self.dataset_indices[indices]
        if self.native_indices is None:return self.source.read(indices)
        ends=np.isin(local_indices,self.episode_ends) if self.episode_ends is not None else np.zeros(len(indices),bool)
        raw=self.native_indices[indices];source=self.source;terminal=source.source_terminal[raw]
        observations=policy_observation(source._obs(source.file['observations'],raw))
        successors=policy_observation(source._obs(source.file['observations'],raw+1))
        take=getattr(source,'_take',h5_take)
        actions=take(source.file['actions'],raw).astype(np.float32)
        following=take(source.file['actions'],raw+1).astype(np.float32)
        return dict(observations=observations,next_observations=successors,actions=actions,next_actions=following,
          rewards=take(source.file['rewards'],raw).astype(np.float32).reshape(-1),masks=(1-terminal).astype(np.float32),
          terminals=ends,terminated=terminal,truncated=source.source_timeout[raw]&~terminal,
          next_action_valid=~(terminal|source.source_timeout[raw]),next_observation_valid=~terminal,source_indices=raw)

    def _fit(self):
        normal=self.protocol.get('observation_normalization',False)
        if normal not in (None,False,True,'none','identity','standard'):
            raise PendingPreprocessing(f'Unimplemented required observation normalization: {normal}')
        need_obs=normal is True or normal=='standard'
        identity=('none','no','identity','saved_benchmark_rewards_no_transform')
        ranges=('return_range_x1000','iql_locomotion','iql_mujoco','traj_normalize')
        whiten=('normalize','white','reward_normalize')
        affine=('negative_indicator','subtract1','iql_antmaze','cql_antmaze','antmaze','antmaze100','antmaze_x100')
        if self.reward not in identity+ranges+whiten+affine:raise PendingPreprocessing(f'Unresolved required reward preprocessing: {self.reward}')
        if not need_obs and self.reward not in ranges+whiten:return
        observations=[];rewards=[];ends=[]
        for first in range(0,self._base_length(),65536):
            last=min(first+65536,self._base_length());batch=self._raw(np.arange(first,last))
            if need_obs:
                if isinstance(batch['observations'],dict):raise PendingPreprocessing('Native vector observation normalization cannot be applied to image inputs; declare an explicit image-port transform')
                observations.append(batch['observations'])
            if self.reward in ranges+whiten:
                rewards.append(batch['rewards']);boundary=np.asarray(batch['terminals'],bool).copy()
                if self.reward in ranges and self.method in ('iql','dac','idql'):
                    if isinstance(batch['observations'],dict):raise PendingPreprocessing('Source trajectory-return normalization requires its native vector observations')
                    nxtobs=self._raw(np.arange(first+1,min(last+1,self._base_length())))['observations']
                    count=len(nxtobs)
                    boundary[:count]=(np.linalg.norm(nxtobs-batch['next_observations'][:count],axis=-1)>1e-6)|(batch['masks'][:count]==0)
                    if last==self._base_length():boundary[-1]=True
                elif self.method=='diffusion_ql' and self.reward=='iql_locomotion':boundary=batch['masks']==0
                ends.append(boundary)
        if need_obs:
            values=np.concatenate(observations);std=values.std(0)
            if self.method=='bdpo':std=np.where(std==0,1,std)
            else:std=std+1e-3
            self.obs_stats=dict(mean=values.mean(0).tolist(),std=std.tolist())
        if rewards:
            values=np.concatenate(rewards)
            if self.reward in whiten:
                ddof=1 if self.method=='diffusion_ql' and self.reward=='normalize' else 0
                if self.method=='diffusion_ql' and self.reward=='normalize':
                    import torch
                    tensor=torch.from_numpy(values);mean,std=float(tensor.mean()),float(tensor.std())
                else:mean,std=float(values.mean()),float(values.std(ddof=ddof))
                self.reward_stats=dict(mean=mean,std=std,ddof=ddof)
                if not self.reward_stats['std']>0:raise ValueError('Reward standard deviation is zero')
            else:
                total=np.zeros(1,np.float32) if self.method=='bdpo' else 0.;returns=[]
                for reward,end in zip(values,np.concatenate(ends)):
                    total+=reward
                    if end:returns.append(float(np.asarray(total).reshape(-1)[0]));total=np.zeros(1,np.float32) if self.method=='bdpo' else 0.
                if not returns:raise ValueError('Source return normalization found no completed trajectories')
                gap=max(returns)-min(returns)
                if gap<=0:raise ValueError('Source trajectory-return range is zero')
                lengths=np.diff(np.r_[-1,np.flatnonzero(np.concatenate(ends))])
                scale=float(int(np.mean(lengths))) if self.reward=='traj_normalize' else 1000.
                self.reward_stats=dict(return_min=min(returns),return_max=max(returns),return_gap=gap,scale=scale)

    def _transform_reward(self,reward):
        value=np.asarray(reward).copy();name=self.reward
        if name=='negative_indicator':return -(value!=0).astype(np.float32)
        if name in ('subtract1','iql_antmaze'):return value-1.
        if name=='cql_antmaze':return (value-.5)*4.
        if name=='antmaze':return (value-.25)*2.
        if name in ('antmaze100','antmaze_x100'):return value*100.
        if name in ('normalize','white','reward_normalize'):return (value-self.reward_stats['mean'])/self.reward_stats['std']
        if 'return_gap' in self.reward_stats:
            gap,scale=self.reward_stats['return_gap'],self.reward_stats['scale']
            if self.method=='bdpo':return value*(scale/gap)
            if self.method=='dac':return scale*value/gap
            value/=gap;value*=scale
        return value

    def read(self,indices):
        batch=self._raw(indices);self.samples_read+=len(batch['actions'])
        batch['rewards']=self._transform_reward(batch['rewards'])
        if self.clip is not None:
            for name in ('actions','next_actions'):
                if name in batch:batch[name]=np.clip(batch[name],-1+self.clip,1-self.clip)
        if self.obs_stats:
            mean=np.asarray(self.obs_stats['mean'],np.float32);std=np.asarray(self.obs_stats['std'],np.float32)
            for name in ('observations','next_observations'):batch[name]=(batch[name]-mean)/std
        return batch

    def sample(self,batch_size):
        if self.native and getattr(self.source,'sampling_schedule',None)=='source_cyclic':
            return self.transform_batch(self.active_source.sample(batch_size))
        if self.scan=='bdpo':
            if self.position+batch_size>=len(self.order):self.rng.shuffle(self.order);self.position=0
            indices=self.order[self.position:self.position+batch_size];self.position+=batch_size
        elif self.scan=='dac':
            # Source slice is a view: end-of-scan shuffle changes the final slice
            # before array indexing. Preserve this source behavior explicitly.
            indices=self.order[self.position:self.position+batch_size];self.position+=batch_size
            if self.position>=len(self.order):self.rng.shuffle(self.order);self.position=0
        else:indices=self.rng.randint(len(self),size=batch_size)
        return self.transform_batch(self.read(indices))

    def transform_batch(self,batch):
        augmentation=self.protocol.get('image_augmentation')
        if augmentation is None:return batch
        if not self.native or self.method not in ('fql','ifql','fac') or augmentation.get('padding')!=3 or augmentation.get('paired') is not True:
            raise PendingPreprocessing('Unsupported declared source image augmentation')
        from doublemdp.agents.flow.augmentation import augment_images
        return augment_images(batch,self.rng,augmentation['probability'])

    def state_dict(self):
        return dict(identity=self.identity,source=self.source.state_dict(),rng=self.rng.get_state(),samples_read=self.samples_read,order=None if self.order is None else self.order.copy(),position=self.position)
    def load_state_dict(self,state):
        if state['identity']!=self.identity:raise ValueError('Frozen preprocessing/source/split identity changed')
        self.source.load_state_dict(state['source']);self.rng.set_state(state['rng']);self.samples_read=state['samples_read']
        self.order=None if state['order'] is None else state['order'].copy();self.position=state['position']
    def prepare_step(self,step):
        if self.dataset_indices is not None:return  # Global immutable subset, independent of active shard.
        if hasattr(self.source,'prepare_step'):
            if self.obs_stats or self.subset is not None or self.scan or self.reward_stats:
                raise PendingPreprocessing('Shard changes with fitted native transforms require an explicit frozen global training-source transform')
            self.source.prepare_step(step)
            active=getattr(self.source,'active_source',self.source)
            self.episode_starts=getattr(active,'episode_starts',None);self.episode_ends=getattr(active,'episode_ends',None)
    def close(self):
        if hasattr(self.source,'close'):self.source.close()
    def verify_immutable(self):
        if hasattr(self.source,'verify_immutable'):self.source.verify_immutable()


def prepare_source(source,config):
    """Freeze source transforms independently of a run's scientific claim."""
    if 'preprocessing_profile' not in config:return PreparedSource(source,config)
    from doublemdp.registry import PROTOCOLS
    profile=config['preprocessing_profile']
    if profile not in PROTOCOLS:raise ValueError(f'Unknown preprocessing_profile: {profile}; expected one of {PROTOCOLS}')
    effective=deepcopy(config);effective['profile']=profile
    prepared=PreparedSource(source,effective)
    # These are run provenance, not numeric dataset identity. Native and smoke
    # runs with identical transforms retain identical sampler identities.
    prepared.metadata.update(run_profile=config.get('profile'),preprocessing_profile=profile)
    return prepared


def load_legacy_sharded_source(config):
    """Map legacy RQL100M queue configs onto pre-frozen numeric shard loading.

    Preserve sorted cyclic replacement, un-clipped actions, source episode/start
    sampling and a continuous private sampler RNG. No old100M optimizer result
    exists; old blocked queue entries can use their unchanged public config.
    """
    from pathlib import Path
    import json
    from doublemdp.benchmarks.inventory import inventory
    from doublemdp.benchmarks.ogbench import ShardedOGBenchSource
    name=config['env']
    candidates=[row for row in inventory() if row['benchmark']=='ogbench' and row.get('shards',1)>1
                and row.get('protocol')=='reward_single_task' and (row.get('api_name')==name or row['id']=='ogbench:'+name)]
    if len(candidates)!=1:raise ValueError('Legacy100M name must identify exactly one registered large single-task dataset')
    path=Path(config['shard_manifest']).resolve();manifest=json.loads(path.read_text())
    declared=sorted(str((Path(value) if Path(value).is_absolute() else path.parent/value).resolve()) for value in manifest.get('shards',[]))
    source=ShardedOGBenchSource(candidates[0],path,seed=config.get('seed',0),sampling_schedule='source_cyclic',
                               shard_interval=config.get('shard_interval',1000),sort_shards=True,clip_actions=None,protocol_version='1.2.0')
    if declared!=[str(value.resolve()) for value in source.paths]:raise ValueError('Legacy shard path list and verified records disagree')
    source.freeze_preprocessing()
    source.metadata['legacy_shard_adapter']='frozen_numeric_rql_source_cyclic_v1';source.identity=digest(source.metadata)
    adapter_config=dict(method=config['method'],profile='native_reproduction',protocol=dict(benchmark_version='1.2.0',
                        reward_preprocessing='negative_indicator' if config.get('sparse',False) else 'identity',action_clip_epsilon=None,
                        sampling='source episode uniform then uniform start; sorted cyclic shards'))
    return prepare_source(source,adapter_config)
