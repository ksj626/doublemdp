"""Official OGBench environment API plus memory-mapped source-equivalent data."""
from __future__ import annotations
import importlib.metadata
import json
import fcntl
import os
from pathlib import Path
import numpy as np
from .common import IndexedSource,immutable_npz_arrays,digest,tree_concat,tree_index,policy_observation
from .inventory import resolve,sha256


def make_eval_env(spec,*,success_timing=None,frame_stack=1,protocol_version="1.2.0",**kwargs):
    spec=resolve(spec)
    requested=kwargs.pop("required_version",protocol_version)
    if requested=="1.1.0":
        if success_timing not in (None,"post"):raise ValueError("Native1.1 only defines successor-based environment success")
        from .bridge import ProcessEnv
        spec.update(source_commit="22ec8574276b962db5b5447c647508c522ba7ec9",release="1.1.0")
        return ProcessEnv(spec,frame_stack=frame_stack,required_version=requested,**kwargs)
    import ogbench
    version=importlib.metadata.version("ogbench")
    if version!=requested:raise RuntimeError(f"OGBench protocol requires {requested}; runtime is {version}")
    if success_timing is not None:kwargs["success_timing"]=success_timing
    env=ogbench.make_env_and_datasets(spec["api_name"],env_only=True,**kwargs)
    if spec["protocol"].startswith("goal_conditioned") or frame_stack>1 or spec["modality"]=="image":
        env=ObservationWrapper(env,spec,frame_stack)
    return env


class ObservationWrapper:
    """Legitimate observation/goal inputs, and episode-reset frame stacking."""
    def __init__(self,env,spec,frame_stack=1):self.env,self.spec,self.frame_stack=env,spec,int(frame_stack)
    def __getattr__(self,name):return getattr(self.env,name)
    def _pack(self,ob):
        self.frames=(self.frames+[np.asarray(ob).copy()])[-self.frame_stack:]
        value=np.concatenate(self.frames,axis=-1) if self.frame_stack>1 else self.frames[-1]
        if self.spec["protocol"].startswith("goal_conditioned"):
            return {"image" if self.spec["modality"]=="image" else "state":value,"goal":self.goal.copy()}
        return {"image":value} if self.spec["modality"]=="image" else value
    def reset(self,**kwargs):
        ob,info=self.env.reset(**kwargs);self.goal=np.asarray(info.get("goal",ob));
        if self.frame_stack>1 and self.spec["protocol"]!="goal_conditioned_oracle_goal":self.goal=np.concatenate([self.goal]*self.frame_stack,axis=-1)
        self.frames=[np.asarray(ob).copy()]*(self.frame_stack-1)
        return policy_observation(self._pack(ob)),info
    def step(self,action):
        ob,r,t,tr,info=self.env.step(action);return policy_observation(self._pack(ob)),r,t,tr,info
    def close(self):return self.env.close()


class OGBenchSource(IndexedSource):
    def __init__(self,spec,path,*,split="train",seed=0,cache_dir=None,frame_stack=1,goal_sampling=None,clip_actions=None,protocol_version="1.2.0",preprocessing_mode="prepare"):
        spec=resolve(spec)
        if protocol_version not in ("1.1.0","1.2.0"):raise ValueError("Unaudited OGBench protocol version")
        self.protocol_version=protocol_version
        if preprocessing_mode not in ("prepare","cache_only"):raise ValueError("Unknown preprocessing mode")
        self.preprocessing_mode=preprocessing_mode;self.preprocessing_frozen=preprocessing_mode=="cache_only";self.label_cache=None
        if protocol_version=="1.1.0":spec.update(source_commit="22ec8574276b962db5b5447c647508c522ba7ec9",release="1.1.0")
        self.spec,self.frame_stack,self.goal_sampling,self.clip_actions=spec,int(frame_stack),goal_sampling,clip_actions
        if self.frame_stack<1:raise ValueError("frame_stack must be positive")
        if spec["protocol"].startswith("goal_conditioned") and goal_sampling is None:
            raise ValueError("Goal-conditioned data requires an explicit goal_sampling policy; no hidden hindsight relabeling")
        self.raw,source=immutable_npz_arrays(path,cache_dir)
        terminals=np.asarray(self.raw["terminals"],dtype=bool)
        if not terminals[-1]:raise ValueError("Official compact OGBench source must end with a final observation marker")
        self.raw_ends=np.flatnonzero(terminals)
        self.raw_starts=np.r_[0,self.raw_ends[:-1]+1]
        self.indices=np.flatnonzero(~terminals)
        self.episode=np.searchsorted(self.raw_ends,self.indices)
        self.ends=self.raw_ends[self.episode]
        self.episode_ends=np.searchsorted(self.indices,self.raw_ends)-1
        self.episode_starts=np.r_[0,self.episode_ends[:-1]+1]
        self.preprocessed={}
        if spec["protocol"]=="reward_single_task" or spec["protocol"]=="goal_conditioned_oracle_goal":
            # All simulator-derived relabeling is finished before this source can
            # supply an optimizer batch. No env is retained by the data object.
            self._prepare_labels(source)
        metadata={"benchmark":"ogbench","spec_id":spec["id"],"source":source,"split":split,"protocol":spec["protocol"],
            "version":protocol_version,"source_commit":spec["source_commit"],"frame_stack":self.frame_stack,"goal_sampling":goal_sampling,
            "clip_actions":clip_actions,"transitions":len(self.indices),"reward_timing":"current state source dataset labels", "evaluation_reward_timing":"successor state" if protocol_version=="1.1.0" else "current state", "raw_final_row_actions":"genuine recorded actions, usable as predecessor next_actions",
            "sequence_boundaries":"raw final observation markers shifted one row; independent of task success",
            "preprocessing":"official load_dataset index map + official relabel_dataset/add_oracle_reps in bounded chunks",
            "preprocessing_frozen":self.preprocessing_frozen,"label_cache":self.label_cache}
        super().__init__(metadata,seed)

    def _prepare_labels(self,source):
        cache=Path(source["mmap_cache"])/digest({"spec":self.spec["id"],"source_commit":self.spec["source_commit"]})
        completion=cache/"complete.json"
        if not completion.exists():
            if self.preprocessing_mode=="cache_only":
                raise RuntimeError(f"Frozen OGBench label cache missing: {completion}; preprocessing must finish before optimization")
            cache.mkdir(exist_ok=True)
            with (cache/".prepare.lock").open("a") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                if not completion.exists():self._build_labels(cache,completion)
        labels=json.loads(completion.read_text())
        required={"rewards","masks"} if self.spec["protocol"]=="reward_single_task" else {"oracle_reps"}
        if not required<=labels.keys():raise ValueError("Incomplete OGBench label-cache manifest")
        for key,checksum in labels.items():
            if key not in ("rewards","masks","oracle_reps"):raise ValueError("Unexpected derived label cache key")
            path=cache/f"{key}.npy"
            if sha256(path)!=checksum:raise ValueError("Derived OGBench reward/goal cache changed")
            value=np.load(path,mmap_mode="r",allow_pickle=False)
            if len(value)!=len(self.indices):raise ValueError("Derived label-cache row count differs")
            self.preprocessed[key]=value
        self.label_cache={"manifest":str(completion),"manifest_sha256":sha256(completion),"labels":labels,
                          "source_sha256":source["sha256"],"source_commit":self.spec["source_commit"],
                          "protocol_version":self.protocol_version,"rows":len(self.indices)}

    def _build_labels(self,cache,completion):
        # The sole simulator-dependent path, unreachable in cache_only mode.
        if self.preprocessing_mode!="prepare":raise RuntimeError("Frozen preprocessing cannot construct a simulator")
        if self.protocol_version=="1.2.0":from ogbench.relabel_utils import relabel_dataset,add_oracle_reps
        env=make_eval_env(self.spec,protocol_version=self.protocol_version)
        try:
            source_env=env.env if isinstance(env,ObservationWrapper) else env
            outputs={}
            for first in range(0,len(self.indices),65536):
                idx=self.indices[first:first+65536]
                batch={key:np.asarray(self.raw[key][idx]) for key in ("qpos","qvel","button_states") if key in self.raw}
                if self.protocol_version=="1.1.0":batch.update(env.preprocess_labels(batch))
                elif self.spec["protocol"]=="reward_single_task":relabel_dataset(self.spec["environment"],source_env,batch)
                else:add_oracle_reps(self.spec["environment"],source_env,batch)
                for key in ("rewards","masks","oracle_reps"):
                    if key not in batch:continue
                    if key not in outputs:outputs[key]=np.lib.format.open_memmap(cache/f"{key}.npy",mode="w+",dtype=batch[key].dtype,shape=(len(self.indices),*batch[key].shape[1:]))
                    outputs[key][first:first+len(idx)]=batch[key]
            for value in outputs.values():value.flush()
            labels={key:sha256(cache/f"{key}.npy") for key in outputs}
            temporary=completion.with_name(f"complete.{os.getpid()}.tmp")
            temporary.write_text(json.dumps(labels,sort_keys=True));os.replace(temporary,completion)
        finally:env.close()

    def freeze_preprocessing(self):
        """Forbid future simulator relabeling; preserve sampler and numeric rows."""
        self.verify_immutable()
        if self.preprocessing_frozen:return self
        self.preprocessing_mode="cache_only"
        if self.spec["protocol"] in ("reward_single_task","goal_conditioned_oracle_goal"):
            self._prepare_labels(self.metadata["source"])
        self.preprocessing_frozen=True
        self.metadata.update(preprocessing_frozen=True,label_cache=self.label_cache)
        self.identity=digest(self.metadata)
        return self

    def verify_immutable(self):
        source=self.metadata['source']
        raw,verified=immutable_npz_arrays(source['path'],Path(source['mmap_cache']).parent)
        if verified!=source:raise ValueError('OGBench source identity changed during use')
        self.raw=raw
        if self.preprocessing_frozen and self.label_cache is not None:
            expected=self.label_cache
            self._prepare_labels(source)
            if self.label_cache!=expected:raise ValueError('Frozen OGBench label-cache identity changed during use')

    def __len__(self):return len(self.indices)

    def _obs(self,raw_indices,starts):
        frames=[np.asarray(self.raw["observations"][np.maximum(raw_indices-offset,starts)]) for offset in reversed(range(self.frame_stack))]
        value=np.concatenate(frames,axis=-1) if self.frame_stack>1 else frames[0]
        return value

    def _goals(self,logical_indices):
        policy=self.goal_sampling
        probabilities=np.array([policy.get("current",0),policy.get("future",0),policy.get("random",0)],dtype=float)
        if not np.isclose(probabilities.sum(),1) or np.any(probabilities<0):raise ValueError("Goal sampling probabilities must sum to one")
        idx=logical_indices
        raw_idx=self.indices[idx]
        end=self.ends[idx]-1  # source regular-dataset terminal transition state
        sampler=policy.get('sampler')
        if sampler not in (None,'ogbench_gcdataset_v1'):raise ValueError('Unknown explicit goal sampler')
        if sampler=='ogbench_gcdataset_v1':
            # Exact pinned OGBench GCDataset.sample_goals draw order, replacing
            # its global np.random with this checkpointed private RandomState.
            # Logical indices are the official regular (non-final-marker) rows.
            random_goal=self.rng.randint(len(self),size=len(idx))
            final=self.episode_ends[self.episode[idx]]
            if policy.get('geometric',False):
                discount=float(policy['discount'])
                if not 0<=discount<1:raise ValueError('Geometric goal discount must lie in [0,1)')
                future_goal=np.minimum(idx+self.rng.geometric(1-discount,size=len(idx)),final)
            else:
                distance=self.rng.rand(len(idx))
                future_goal=np.round(np.minimum(idx+1,final)*distance+final*(1-distance)).astype(int)
            if probabilities[0]==1:
                goal_idx=idx
            else:
                goal_idx=np.where(self.rng.rand(len(idx))<probabilities[1]/(1-probabilities[0]),future_goal,random_goal)
                goal_idx=np.where(self.rng.rand(len(idx))<probabilities[0],idx,goal_idx)
            raw_goal=self.indices[goal_idx]
            if self.spec['protocol']=='goal_conditioned_oracle_goal':
                goals=np.asarray(self.preprocessed['oracle_reps'][goal_idx])
            else:
                goals=self._obs(raw_goal,self.raw_starts[self.episode[goal_idx]])
            successes=(goal_idx==idx).astype(np.float32)
            return goals,successes-(1. if policy.get('negative_reward',True) else 0.),1-successes
        if policy.get("geometric",False):
            future=np.minimum(raw_idx+self.rng.geometric(1-policy["discount"],size=len(idx)),end)
        else:
            distance=self.rng.rand(len(idx))
            future=np.rint(np.minimum(raw_idx+1,end)*distance+end*(1-distance)).astype(np.int64)
        random_raw=self.indices[self.rng.randint(len(self),size=len(idx))]
        choice=self.rng.choice(3,size=len(idx),p=probabilities)
        raw_goal=np.where(choice==0,raw_idx,np.where(choice==1,future,random_raw))
        if self.spec["protocol"]=="goal_conditioned_oracle_goal":
            # Raw indices map to valid transition rows; goals above exclude final markers.
            logical_goal=np.searchsorted(self.indices,raw_goal)
            goals=np.asarray(self.preprocessed["oracle_reps"][logical_goal])
        else:
            goals=self._obs(raw_goal,self.raw_starts[np.searchsorted(self.raw_ends,raw_goal)])
        successes=(raw_goal==raw_idx).astype(np.float32)
        return goals,successes-(1. if policy.get("negative_reward",True) else 0.),1-successes

    def read(self,indices):
        logical=np.asarray(indices,dtype=np.int64).reshape(-1);idx=self.indices[logical]
        episode=self.episode[logical];starts=self.raw_starts[episode]
        obs=self._obs(idx,starts);nxt=self._obs(idx+1,starts)
        if self.spec["protocol"].startswith("goal_conditioned"):
            goals,rewards,masks=self._goals(logical)
            key="image" if self.spec["modality"]=="image" else "state"
            obs,nxt={key:obs,"goal":goals},{key:nxt,"goal":goals.copy()}
        else:
            rewards=np.asarray(self.preprocessed["rewards"][logical]);masks=np.asarray(self.preprocessed["masks"][logical])
            if self.spec["modality"]=="image":obs,nxt={"image":obs},{"image":nxt}
        actions=np.asarray(self.raw["actions"][idx]);next_actions=np.asarray(self.raw["actions"][idx+1])
        if self.clip_actions is not None:
            actions=np.clip(actions,-1+self.clip_actions,1-self.clip_actions)
            next_actions=np.clip(next_actions,-1+self.clip_actions,1-self.clip_actions)
        boundary=np.asarray(self.raw["terminals"][idx+1],dtype=bool);terminated=masks==0
        self.samples_read+=len(logical)
        return {"observations":policy_observation(obs),"next_observations":policy_observation(nxt),"actions":actions,"next_actions":next_actions,
            "next_action_valid":np.ones(len(idx),dtype=bool),"next_observation_valid":np.ones(len(idx),dtype=bool),
            "rewards":rewards,"masks":masks,"terminated":terminated,"truncated":boundary&~terminated,
            "terminals":boundary,"episode_id":episode,"source_indices":idx}


class ShardedOGBenchSource(IndexedSource):
    """Full manifest validation, one active memory-mapped shard, exact sampler state."""
    def __init__(self,spec,manifest_path,*,seed=0,sampling_schedule="global_uniform",shard_interval=1000,sort_shards=False,**kwargs):
        if sampling_schedule not in ("global_uniform","source_cyclic"):raise ValueError("Unknown shard schedule")
        if shard_interval<1:raise ValueError("shard_interval must be positive")
        self.sampling_schedule,self.shard_interval,self.last_step=sampling_schedule,int(shard_interval),0
        self.spec=resolve(spec);self.kwargs=kwargs
        self.protocol_version=kwargs.get("protocol_version","1.2.0")
        if self.protocol_version=="1.1.0":self.spec.update(source_commit="22ec8574276b962db5b5447c647508c522ba7ec9",release="1.1.0")
        path=Path(manifest_path).resolve();manifest=json.loads(path.read_text())
        records=manifest.get("records",[])
        if sort_shards:records=sorted(records,key=lambda record:str((Path(record["path"]) if Path(record["path"]).is_absolute() else path.parent/record["path"]).resolve()))
        expected=self.spec["shards"]
        if len(records)!=expected:raise ValueError(f"Expected all {expected} source shards; no smaller-data substitution")
        self.paths=[];self.counts=[];validation=[]
        hashes=set()
        for record in records:
            shard=Path(record["path"]);shard=shard if shard.is_absolute() else path.parent/shard
            checksum=sha256(shard)
            if checksum!=record["sha256"] or checksum in hashes:raise ValueError("Shard checksum changed or duplicate contents")
            hashes.add(checksum)
            with np.load(shard,allow_pickle=False) as arrays:count=int(np.sum(1-arrays["terminals"]))
            if count!=record["transitions"]:raise ValueError("Actual shard count differs")
            partner=shard.with_name(shard.stem+"-val.npz")
            if not partner.exists():raise FileNotFoundError(f"Missing official validation partner: {partner}")
            with np.load(partner,allow_pickle=False) as arrays:validation_count=int(np.sum(1-arrays["terminals"]))
            validation_checksum=sha256(partner)
            if record.get("validation_sha256",validation_checksum)!=validation_checksum:raise ValueError("Validation shard checksum changed")
            validation.append({"path":str(partner),"sha256":validation_checksum,"transitions":validation_count})
            self.paths.append(shard);self.counts.append(count)
        if sum(self.counts)<self.spec["transition_count"]:raise ValueError("Insufficient transitions for declared large dataset")
        self.offsets=np.r_[0,np.cumsum(self.counts)];self.active=None;self.active_index=None
        if "total_transitions" in manifest and sum(self.counts)!=manifest["total_transitions"]:raise ValueError("Verified processed transition count differs from manifest total")
        self.preprocessing_frozen=False;self.frozen_labels={};self.frozen_sources={};self.validation_paths=[Path(record["path"]) for record in validation]
        super().__init__({"benchmark":"ogbench","spec_id":self.spec["id"],"manifest_sha256":sha256(path),"records":records,"version":self.protocol_version,"release":self.protocol_version,"source_commit":self.spec["source_commit"],
            "transitions":int(self.offsets[-1]),"all_shards_verified":True,"validation_records":validation,"source_options":kwargs,
            "sampling_schedule":sampling_schedule,"shard_interval":self.shard_interval,"split":kwargs.get("split","train"),"preprocessing_frozen":False,"shard_order":"sorted_path" if sort_shards else "manifest_order"},seed)
    def freeze_preprocessing(self):
        """Prepare every declared train/validation shard before the first update.

        Only one shard's memmaps and a bounded label chunk are live at once.
        No images are inflated into a full in-memory observation array.
        """
        if self.preprocessing_frozen:return self
        records=[];frozen={};raw_hashes={};options=dict(self.kwargs);options.pop("preprocessing_mode",None)
        for split,paths in (("train",self.paths),("validation",self.validation_paths)):
            for index,path in enumerate(paths):
                child=OGBenchSource(self.spec,path,**dict(options,split=split,preprocessing_mode="prepare"))
                try:
                    child.freeze_preprocessing()
                    labels=child.label_cache
                    records.append({"split":split,"index":index,"path":str(path),"source_sha256":child.metadata["source"]["sha256"],"label_cache":labels})
                    if split=="train":
                        frozen[index]=digest(labels);raw_hashes[index]=child.metadata["source"]["sha256"]
                finally:child.close()
                del child
        previous=self.active_index
        if self.active is not None:self.active.close()
        self.active=None;self.active_index=None;self.frozen_labels=frozen;self.frozen_sources=raw_hashes;self.preprocessing_frozen=True
        self.metadata.update(preprocessing_frozen=True,preprocessing_phase="all declared train and validation shards prepared before optimization",
                             frozen_preprocessing_records=records,frozen_preprocessing_sha256=digest(records))
        self.identity=digest(self.metadata)
        if previous is not None:self._open(previous)
        return self

    def __len__(self):return int(self.offsets[-1])
    def verify_immutable(self):
        if not self.preprocessing_frozen:raise RuntimeError('Freeze all shards before verifying training integrity')
        for record in self.metadata['frozen_preprocessing_records']:
            options=dict(self.kwargs,split=record['split'],preprocessing_mode='cache_only')
            child=OGBenchSource(self.spec,record['path'],**options)
            try:
                if child.metadata['source']['sha256']!=record['source_sha256'] or child.label_cache!=record['label_cache']:
                    raise ValueError('Frozen shard source/cache identity changed during use')
            finally:child.close()
            del child
    def prepare_step(self,step):
        self.last_step=int(step)
        if self.sampling_schedule=="source_cyclic":self._open((self.last_step//self.shard_interval)%len(self.paths))
    def sample(self,batch_size):
        if self.sampling_schedule=="global_uniform":return super().sample(batch_size)
        source=self.active_source
        return self.read(self.rng.randint(len(source),size=batch_size)+self.offsets[self.active_index])
    def state_dict(self):
        return {**super().state_dict(),"active_index":self.active_index,"last_step":self.last_step}
    def load_state_dict(self,state):
        super().load_state_dict(state);self.last_step=state["last_step"]
        if state["active_index"] is not None:self._open(state["active_index"])
    @property
    def active_source(self):
        return self._open(0 if self.active_index is None else self.active_index)
    def _open(self,index):
        if self.active_index!=index:
            if self.active is not None:self.active.close()
            self.active=None;self.active_index=None
            options=dict(self.kwargs)
            if self.preprocessing_frozen:options["preprocessing_mode"]="cache_only"
            self.active=OGBenchSource(self.spec,self.paths[index],**options)
            if self.preprocessing_frozen and (digest(self.active.label_cache)!=self.frozen_labels[index] or self.active.metadata["source"]["sha256"]!=self.frozen_sources[index]):
                self.active.close();self.active=None;self.active_index=None
                raise ValueError("Frozen shard preprocessing identity changed")
            self.active_index=index
        return self.active
    def read(self,indices):
        indices=np.asarray(indices,dtype=np.int64)
        shard_ids=np.searchsorted(self.offsets[1:],indices,side="right")
        batches=[];positions=[]
        for shard in np.unique(shard_ids):
            chosen=np.flatnonzero(shard_ids==shard)
            source=self._open(int(shard));source.rng.set_state(self.rng.get_state())
            batch=source.read(indices[chosen]-self.offsets[shard]);self.rng.set_state(source.rng.get_state())
            batch["episode_id"]=batch["episode_id"]+int(sum(self.counts[:shard]))
            batches.append(batch);positions.extend(chosen)
        self.samples_read+=len(indices)
        return tree_index(tree_concat(batches),np.argsort(positions))
    def close(self):
        if self.active is not None:self.active.close()
