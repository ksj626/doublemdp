"""Trajectory-aware HDF5 streaming for D4RL and core Robomimic."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from .common import IndexedSource,h5_take,tree_concat,tree_index,policy_observation,_file_signature
from .inventory import resolve,sha256


def _image(value,side=None):
    value=np.asarray(value)
    if value.ndim==2 and side and value.shape[-1]==side*side*3:value=value.reshape(len(value),side,side,3)
    if value.dtype!=np.uint8:
        if value.min()>=0 and value.max()<=1:value=np.rint(value*255)
        elif value.min()<0 or value.max()>255:raise ValueError("Unknown image normalization; configure an audited transform")
        value=np.rint(value).astype(np.uint8)
    return value


class D4RLSource(IndexedSource):
    def __init__(self,spec,path,*,seed=0,split="train",preprocessing="legacy_qlearning",clip_actions=None,cache_bytes=256*1024**2):
        import h5py
        self.spec=resolve(spec);self.path=Path(path).resolve();self.file=h5py.File(self.path,"r")
        self._source_signature=_file_signature(self.path)
        # Native loaders hold small state datasets in memory. Cache only exact
        # raw numeric bytes; indexing, transforms and RNG stay in their original
        # paths. Larger fields continue streaming within this per-source bound.
        if cache_bytes<0:raise ValueError("D4RL cache byte limit must be nonnegative")
        self._row_cache={};self.read_cache={"limit_bytes":int(cache_bytes),"bytes":0,"fields":[]}
        def cache_field(name,value):
            if isinstance(value,h5py.Group):
                for key,child in value.items():cache_field(name+'/'+key,child)
            elif value.dtype.kind in 'biufc' and value.size*value.dtype.itemsize<=cache_bytes-self.read_cache['bytes']:
                array=np.asarray(value);array.flags.writeable=False
                self._row_cache[value.name]=array
                self.read_cache['bytes']+=array.nbytes;self.read_cache['fields'].append(name)
        # Prioritize compact action/reward arrays even for image datasets.
        for name in ('actions','rewards','next_actions','observations','next_observations'):
            if name in self.file:cache_field(name,self.file[name])
        self.clip_actions=clip_actions
        if preprocessing not in ("legacy_qlearning","boundary_safe"):raise ValueError("Unknown explicit D4RL preprocessing profile")
        if split!="train":raise ValueError("D4RL has no universal official validation split; provide a frozen explicit episode split")
        n=len(self.file["actions"])
        # Convert after HDF5 reads: some HDF5 builds cannot directly convert
        # floating flag datasets into the NumPy boolean enum dtype.
        true=np.asarray(self.file["terminals"]).astype(bool).reshape(n)
        if "timeouts" in self.file:timeouts=np.asarray(self.file["timeouts"]).astype(bool).reshape(n)
        else:
            timeouts=np.zeros(n,dtype=bool);elapsed=0
            for i in range(n):
                timeouts[i]=elapsed==self.spec["evaluation_horizon"]-1
                if preprocessing=="legacy_qlearning":
                    # Exact upstream qlearning_dataset counter: skipped timeout
                    # resets to zero; a retained true terminal increments to one.
                    elapsed=0 if timeouts[i] else 1 if true[i] else elapsed+1
                else:elapsed=0 if true[i] or timeouts[i] else elapsed+1
        self.source_terminal,self.source_timeout=true,timeouts
        self.episode_ids=np.cumsum(np.r_[False,(true|timeouts)[:-1]])
        self.explicit_next="next_observations" in self.file
        keep=np.ones(n,dtype=bool)
        if preprocessing=="legacy_qlearning":keep=timeouts==0;keep[-1]=False
        elif not self.explicit_next:
            # Maze2D timeouts mark goal changes in one continuous trajectory,
            # unlike reset boundaries; this is a separately labeled profile.
            if self.spec["backend"] not in ("pointmaze","pointmaze_bullet"):keep[timeouts&~true]=False
            if not true[-1]:keep[-1]=False
        self.indices=np.flatnonzero(keep)
        self.boundaries=np.zeros(n,dtype=bool)
        if len(self.indices):
            kept_episodes=self.episode_ids[self.indices]
            self.boundaries[self.indices]=np.r_[kept_episodes[1:]!=kept_episodes[:-1],True]
        self.episode_ends=np.flatnonzero(self.boundaries[self.indices])
        self.episode_starts=np.r_[0,self.episode_ends[:-1]+1]
        metadata={"benchmark":"d4rl","spec_id":self.spec["id"],"path":str(self.path),"sha256":sha256(self.path),
            "source_commit":self.spec["source_commit"],"split":split,"preprocessing":preprocessing,"raw_rows":n,"transitions":len(self.indices),
            "omitted_rows":int(n-len(self.indices)),"explicit_next_observations":self.explicit_next,"clip_actions":clip_actions,
            "missing_terminal_successor":"zero numeric placeholder with next_observation_valid=false, mask=0; terminal reward retained",
            "timeout_semantics":"Maze2D goal-boundary segmentation; others task/time-limit boundaries",
            "normalized_score":{"minimum":self.spec.get("ref_min_score"),"maximum":self.spec.get("ref_max_score"),"factor":100}}
        self.action_affine=None
        if self.spec['backend']=='flow' and self.spec['environment'].startswith('flow-merge'):
            # Source MergePOEnv exposes physical accelerations in [-1.5,1.5].
            # Normalize before any method's bounded-action clipping, and share
            # the inverse with evaluation rather than clipping raw acceleration.
            self.action_affine={'mean':0.,'std':1.5,'kind':'finite_action_bounds','low':-1.5,'high':1.5,
                'source':'d4rl/flow/merge.py max_accel=max_decel=1.5; flow/envs/merge.py action_space'}
            metadata['action_normalization']=self.action_affine
        super().__init__(metadata,seed)
        self.verify_immutable()
    def __len__(self):return len(self.indices)
    def _take(self,dataset,indices):
        cached=self._row_cache.get(dataset.name)
        return cached[np.asarray(indices,dtype=np.int64)] if cached is not None else h5_take(dataset,indices)
    def _obs(self,group,indices):
        import h5py
        if isinstance(group,h5py.Group):value={k:self._take(v,indices) for k,v in group.items()}
        else:value=self._take(group,indices)
        if self.spec["modality"]=="image":
            value=value.get("image") if isinstance(value,dict) else value
            # CARLA source flattens HWC RGB /255, despite a CHW advertised shape.
            return {"image":_image(value,48)}
        return value
    def read(self,indices):
        logical=np.asarray(indices,dtype=np.int64).reshape(-1);idx=self.indices[logical];n=len(self.file["actions"])
        obs=self._obs(self.file["observations"],idx)
        terminal=self.source_terminal[idx];timeout=self.source_timeout[idx]
        if self.explicit_next:
            nxt=self._obs(self.file["next_observations"],idx);next_valid=np.ones(len(idx),bool)
        else:
            next_valid=(idx+1<n)&~terminal
            if self.spec["backend"] not in ("pointmaze","pointmaze_bullet"):next_valid&=~timeout
            nxt=self._obs(self.file["observations"],np.minimum(idx+1,n-1))
            if isinstance(nxt,dict):nxt={k:np.where(next_valid.reshape((-1,)+(1,)*(v.ndim-1)),v,0) for k,v in nxt.items()}
            else:nxt=np.where(next_valid.reshape((-1,)+(1,)*(nxt.ndim-1)),nxt,0)
        actions=self._take(self.file["actions"],idx).astype(np.float32)
        if "next_actions" in self.file:
            next_actions=self._take(self.file["next_actions"],idx).astype(np.float32)
            action_valid=~terminal
        else:
            action_valid=(idx+1<n)&~(terminal|timeout)
            next_actions=self._take(self.file["actions"],np.minimum(idx+1,n-1)).astype(np.float32)
            next_actions=np.where(action_valid.reshape((-1,)+(1,)*(actions.ndim-1)),next_actions,0)
        if self.action_affine is not None:
            actions=(actions-self.action_affine['mean'])/self.action_affine['std']
            next_actions=(next_actions-self.action_affine['mean'])/self.action_affine['std']
        if self.clip_actions is not None:
            actions=np.clip(actions,-1+self.clip_actions,1-self.clip_actions)
            next_actions=np.clip(next_actions,-1+self.clip_actions,1-self.clip_actions)
        self.samples_read+=len(idx)
        return {"observations":policy_observation(obs),"next_observations":policy_observation(nxt),"actions":actions,"next_actions":next_actions,
            "next_action_valid":action_valid,"next_observation_valid":next_valid,"rewards":self._take(self.file["rewards"],idx).astype(np.float32).reshape(-1),
            "terminated":terminal,"truncated":timeout&~terminal,"terminals":self.boundaries[idx],"masks":(~terminal).astype(np.float32),
            "episode_id":self.episode_ids[idx],"source_indices":idx}
    def close(self):self.file.close()
    def verify_immutable(self):
        if _file_signature(self.path)!=self._source_signature:raise ValueError('Immutable D4RL source changed during execution')


class RobomimicSource(IndexedSource):
    def __init__(self,spec,path,*,seed=0,split="train",filter_key=None,observation_keys=None,action_key="actions",done_mode=None,
                 bootstrap_convention="source_dones",require_rewards=True,action_bounds=None):
        import h5py
        self.spec=resolve(spec);self.path=Path(path).resolve();self.file=h5py.File(self.path,"r")
        self.action_key,self.done_mode,self.bootstrap_convention,self.require_rewards=action_key,done_mode,bootstrap_convention,require_rewards
        if bootstrap_convention not in ("source_dones","task_success"):raise ValueError("Unknown bootstrap convention")
        self.observation_keys=list(observation_keys or self.spec["observation_keys"])
        if not self.observation_keys:raise ValueError("Raw simulator state is not policy observations: run official extraction first")
        if self.spec["modality"]=="image" and any(k in ("object","states","qpos","qvel") for k in self.observation_keys):
            raise ValueError("Image policies cannot receive privileged object or simulator state")
        mask=self.file.get("mask")
        key=filter_key or (split if mask is not None and split in mask else None)
        if split in ("valid","validation") and key is None:raise ValueError("Requested held-out filter is unavailable")
        if key is not None:
            if mask is None or key not in mask:raise KeyError(f"Missing HDF5 filter {key}")
            self.demos=[x.decode() if isinstance(x,bytes) else str(x) for x in mask[key][()]]
        else:self.demos=list(self.file["data"].keys())
        self.demos=sorted(self.demos,key=lambda x:int(x.split("_")[-1]))
        if not self.demos:raise ValueError("Requested official filter contains no available demonstrations")
        self.lengths=[]
        for demo in self.demos:
            group=self.file["data"][demo]
            if "obs" not in group or any(k not in group["obs"] for k in self.observation_keys):raise ValueError(f"{demo} lacks selected observations; use official state-to-observation extraction")
            if require_rewards and ("rewards" not in group or "dones" not in group):
                raise ValueError(f"{demo} lacks legitimate reward/done annotations; do not fabricate RL labels")
            if action_key not in group:raise KeyError(f"{demo} has no {action_key}; absolute actions cannot be inferred silently")
            self.lengths.append(len(group[action_key]))
        self.offsets=np.r_[0,np.cumsum(self.lengths)]
        self.episode_starts=self.offsets[:-1].copy();self.episode_ends=self.offsets[1:]-1
        self.env_args=json.loads(self.file["data"].attrs.get("env_args","{}"))
        self.action_affine=None
        if action_bounds is None and (action_key=='actions_abs' or self.spec['backend']=='real_robot'):
            raise ValueError('Absolute-pose and real-robot actions require explicit finite action_bounds; raw physical commands cannot be silently clipped to [-1,1]')
        if action_bounds is not None:
            dimension=self.file['data'][self.demos[0]][action_key].shape[-1]
            low=np.broadcast_to(np.asarray(action_bounds['low'],dtype=np.float32),(dimension,))
            high=np.broadcast_to(np.asarray(action_bounds['high'],dtype=np.float32),(dimension,))
            if not np.all(np.isfinite(low)&np.isfinite(high)&(high>low)):
                raise ValueError('Action bounds must be finite, ordered, and cover each saved action component')
            for demo in self.demos:
                values=self.file['data'][demo][action_key]
                for start in range(0,len(values),65536):
                    chunk=np.asarray(values[start:start+65536])
                    if not np.all(np.isfinite(chunk)) or np.any(chunk<low-1e-5) or np.any(chunk>high+1e-5):
                        raise ValueError('Declared action bounds do not contain the saved training actions')
            self.action_affine={'mean':((low+high)/2).tolist(),'std':((high-low)/2).tolist(),
                'low':low.tolist(),'high':high.tolist(),'kind':'explicit_finite_action_bounds','source':action_bounds.get('source','explicit experiment action bounds')}
        sidecar=self.path.with_suffix(self.path.suffix+".preprocessing.json")
        self.extraction=json.loads(sidecar.read_text()) if sidecar.exists() else None
        if self.extraction and self.extraction.get("sha256")!=sha256(self.path):raise ValueError("Extracted HDF5 differs from its preprocessing provenance checksum")
        if done_mode is None and self.extraction: self.done_mode=self.extraction.get("done_mode")
        metadata={"benchmark":"robomimic","spec_id":self.spec["id"],"path":str(self.path),"sha256":sha256(self.path),
            "source_commit":self.spec["source_commit"],"split":split,"filter_key":key,"demos":self.demos,"transitions":int(self.offsets[-1]),
            "observation_keys":self.observation_keys,"action_key":action_key,"env_args":self.env_args,"done_mode":self.done_mode,
            "bootstrap_convention":bootstrap_convention,"preprocessing":self.extraction,"requires_reward_annotations":require_rewards,
            "termination_semantics":"source dones retained separately; sparse success or done_mode0 identifies true success; unknown dense terminal labels flagged"}
        if self.action_affine is not None:metadata['action_normalization']=self.action_affine
        super().__init__(metadata,seed)
    def __len__(self):return int(self.offsets[-1])
    def _obs(self,group,indices):
        values={key:h5_take(group[key],indices) for key in self.observation_keys}
        if self.spec["modality"]=="image":
            return {key:_image(value) if value.ndim>=4 or key.startswith("image") or key.endswith("_image") else value.astype(np.float32)
                for key,value in values.items()}
        return np.concatenate([value.reshape(len(indices),-1).astype(np.float32) for value in values.values()],axis=-1)
    def read(self,indices):
        indices=np.asarray(indices,dtype=np.int64).reshape(-1)
        demo_ids=np.searchsorted(self.offsets[1:],indices,side="right")
        batches=[];order=[]
        for demo_id in np.unique(demo_ids):
            positions=np.flatnonzero(demo_ids==demo_id);idx=indices[positions]-self.offsets[demo_id]
            group=self.file["data"][self.demos[demo_id]];n=self.lengths[demo_id]
            observations=self._obs(group["obs"],idx)
            if "next_obs" in group:
                nxt=self._obs(group["next_obs"],idx);next_valid=np.ones(len(idx),bool)
            else:
                # Missing last successors cannot be bootstrapped. Re-extract for
                # RL rather than pretending next episode reset is a successor.
                next_valid=idx+1<n
                if self.require_rewards and not next_valid.all():raise ValueError("RL batch includes missing final next_obs; use official extraction without --exclude-next-obs")
                nxt=self._obs(group["obs"],np.minimum(idx+1,n-1))
            boundary=idx==n-1
            source_done=h5_take(group["dones"],idx).astype(bool).reshape(-1) if "dones" in group else boundary
            rewards=h5_take(group["rewards"],idx).astype(np.float32).reshape(-1) if "rewards" in group else None
            known=np.ones(len(idx),bool)
            if "successes" in group:terminated=h5_take(group["successes"],idx).astype(bool).reshape(-1)
            elif self.done_mode==0:terminated=source_done.copy()
            elif "dense" not in self.spec["hdf5_type"] and rewards is not None and self.spec["backend"]!="real_robot":terminated=rewards>0
            else:terminated=source_done&~boundary;known=~(source_done&boundary)
            if self.bootstrap_convention=="task_success" and not known.all():raise ValueError("True task termination is unknown; extract explicit successes or use labeled source_dones protocol")
            next_action_valid=idx+1<n
            actions=h5_take(group[self.action_key],idx).astype(np.float32)
            next_actions=h5_take(group[self.action_key],np.minimum(idx+1,n-1)).astype(np.float32)
            next_actions=np.where(next_action_valid.reshape((-1,)+(1,)*(actions.ndim-1)),next_actions,0)
            if self.action_affine is not None:
                actions=(actions-np.asarray(self.action_affine['mean'],dtype=np.float32))/np.asarray(self.action_affine['std'],dtype=np.float32)
                next_actions=(next_actions-np.asarray(self.action_affine['mean'],dtype=np.float32))/np.asarray(self.action_affine['std'],dtype=np.float32)
                next_actions=np.where(next_action_valid.reshape((-1,)+(1,)*(actions.ndim-1)),next_actions,0)
            batch={"observations":policy_observation(observations),"next_observations":policy_observation(nxt),"actions":actions,"next_actions":next_actions,
                "next_action_valid":next_action_valid,"next_observation_valid":next_valid,"terminated":terminated,"termination_known":known,
                "truncated":boundary&~terminated,"terminals":boundary,"masks":(1-(source_done if self.bootstrap_convention=="source_dones" else terminated)).astype(np.float32),
                "source_dones":source_done,"episode_id":np.full(len(idx),demo_id),"source_indices":idx}
            if rewards is not None:batch["rewards"]=rewards
            batches.append(batch);order.extend(positions)
        self.samples_read+=len(indices)
        return tree_index(tree_concat(batches),np.argsort(order))
    def close(self):self.file.close()
