"""Small numeric streaming contract, immutable identities and split-safe sampling."""
from __future__ import annotations
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import zipfile
import numpy as np


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),default=str).encode()).hexdigest()


def tree_index(tree,indices):
    return {k:tree_index(v,indices) for k,v in tree.items()} if isinstance(tree,dict) else np.asarray(tree[indices])


def tree_concat(trees):
    return {k:tree_concat([t[k] for t in trees]) for k in trees[0]} if isinstance(trees[0],dict) else np.concatenate(trees)


class IndexedSource:
    """No environment/reward callback is retained by training data sources."""
    def __init__(self,metadata,seed=0):
        self.metadata={**metadata,"policy_observation_contract":"state vectors or pixels:uint8 HWC channels in declared order plus legitimate state; explicit goals included"}
        self.rng=np.random.RandomState(seed)
        self.samples_read=0
        self.identity=digest(self.metadata)

    def sample(self,batch_size):
        return self.read(self.rng.randint(len(self),size=batch_size))

    def state_dict(self):
        return {"identity":self.identity,"rng":self.rng.get_state(),"samples_read":self.samples_read}

    def load_state_dict(self,state):
        if state["identity"]!=self.identity:raise ValueError("Dataset/source/split/preprocessing identity changed")
        self.rng.set_state(state["rng"]);self.samples_read=state["samples_read"]

    def close(self):pass

    def __enter__(self):return self
    def __exit__(self,*args):self.close()


def immutable_npz_arrays(path,cache_dir=None):
    """Stream each ZIP member to a .npy file, then mmap; never inflate all images."""
    from .inventory import sha256
    path=Path(path).resolve()
    checksum=sha256(path)
    cache=Path(cache_dir or path.parent/".doublemdp_mmap")/checksum
    cache.mkdir(parents=True,exist_ok=True)
    with (cache/".extract.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        with zipfile.ZipFile(path) as archive:
            members=[name for name in archive.namelist() if name.endswith(".npy")]
            for member in members:
                if Path(member).name!=member:raise ValueError("Nested/unsafe NPZ member")
                target=cache/member
                if not target.exists():
                    with archive.open(member) as source:
                        descriptor,temp=tempfile.mkstemp(prefix=member+".",suffix=".tmp",dir=cache)
                        try:
                            with os.fdopen(descriptor,"wb") as destination:
                                shutil.copyfileobj(source,destination,length=1024*1024)
                                destination.flush();os.fsync(destination.fileno())
                            os.replace(temp,target)
                        finally:
                            if os.path.exists(temp):os.unlink(temp)
    arrays={Path(name).stem:np.load(cache/name,mmap_mode="r",allow_pickle=False) for name in members}
    return arrays,{"path":str(path),"sha256":checksum,"bytes":path.stat().st_size,"mmap_cache":str(cache)}


class ArraySource(IndexedSource):
    def __init__(self,arrays,metadata,seed=0):
        super().__init__(metadata,seed)
        self.arrays=arrays
        self.length=len(arrays["actions"])
    def __len__(self):return self.length
    def read(self,indices):
        indices=np.asarray(indices,dtype=np.int64)
        self.samples_read+=indices.size
        return tree_index(self.arrays,indices)


def h5_take(dataset,indices):
    """h5py requires sorted unique indices; restore requested duplicates/order."""
    unique,inverse=np.unique(np.asarray(indices,dtype=np.int64),return_inverse=True)
    return np.asarray(dataset[unique])[inverse]


class FrozenNormalizer:
    """Fit only explicitly supplied training rows; never fit during evaluation."""
    def __init__(self,mean,std):self.mean,self.std=np.asarray(mean),np.asarray(std)
    @classmethod
    def fit(cls,source,field="observations",batch_size=4096):
        if source.metadata.get("split") not in ("train",None):raise ValueError("Normalization fitting requires training split")
        count,total,squares=0,None,None
        for start in range(0,len(source),batch_size):
            values=source.read(np.arange(start,min(start+batch_size,len(source))))[field]
            if isinstance(values,dict):raise ValueError("Select legitimate low-dimensional keys explicitly; images never use state normalization")
            values=values.astype(np.float64)
            count+=len(values)
            total=values.sum(0) if total is None else total+values.sum(0)
            squares=(values*values).sum(0) if squares is None else squares+(values*values).sum(0)
        mean=total/count;std=np.sqrt(np.maximum(squares/count-mean*mean,0.))+1e-3
        return cls(mean,std)
    def transform(self,x):return (np.asarray(x)-self.mean)/self.std
    def inverse(self,x):return np.asarray(x)*self.std+self.mean
    def state_dict(self):return {"mean":self.mean.tolist(),"std":self.std.tolist()}


def policy_observation(observation):
    """Lossless canonical policy inputs, with no fitted or privileged features.

    Named cameras concatenate along channels in declared dictionary order;
    legitimate proprioception and explicit oracle goals concatenate as state.
    State-goal protocols concatenate both vectors. Their inventory identity
    remains separate from reward-only training.
    """
    if not isinstance(observation,dict):return np.asarray(observation)
    if set(observation)<= {'pixels','state'} and 'pixels' in observation:return {k:np.asarray(v) for k,v in observation.items()}
    values={key:np.asarray(value) for key,value in observation.items()}
    images=[key for key,value in values.items() if value.dtype==np.uint8 and value.ndim>=3]
    if images:
        if any(key in values for key in ('object','states','qpos','qvel')):raise ValueError('Privileged simulator/object state is forbidden in image policy inputs')
        pixels=np.concatenate([values[key] for key in images],axis=-1)
        leading=pixels.shape[:-3]
        low=[value.reshape(leading+(-1,)).astype(np.float32) for key,value in values.items() if key not in images]
        result={'pixels':pixels}
        if low:result['state']=np.concatenate(low,axis=-1)
        return result
    return np.concatenate([value.astype(np.float32) for value in values.values()],axis=-1)
