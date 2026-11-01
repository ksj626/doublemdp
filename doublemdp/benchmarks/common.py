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


# Only signatures certified in this process are trusted. An on-disk manifest
# cannot authenticate its own hashes: a fresh process anchors them to the ZIP.
_VERIFIED_NPZ_CACHES = {}


def _file_signature(path):
    value=Path(path).stat()
    return (value.st_dev,value.st_ino,value.st_size,value.st_mtime_ns,value.st_ctime_ns)


def _stream_sha256(source):
    value=hashlib.sha256()
    for block in iter(lambda:source.read(1024*1024),b''):value.update(block)
    return value.hexdigest()


class _HashReader:
    def __init__(self,source):self.source,self.hash=source,hashlib.sha256()
    def read(self,size):
        value=self.source.read(size);self.hash.update(value);return value


def _extract_npy(archive,member,target):
    with archive.open(member) as source:
        reader=_HashReader(source)
        descriptor,temp=tempfile.mkstemp(prefix=member+'.',suffix='.tmp',dir=target.parent)
        try:
            with os.fdopen(descriptor,'wb') as destination:
                shutil.copyfileobj(reader,destination,length=1024*1024)
                destination.flush();os.fsync(destination.fileno())
            os.replace(temp,target)
        finally:
            if os.path.exists(temp):os.unlink(temp)
    return reader.hash.hexdigest()


def _certify_npy(target,expected_sha256,expected_bytes):
    if target.is_symlink():raise ValueError('NPZ cache member must not be a symlink')
    before=_file_signature(target)
    with target.open('rb') as source:checksum=_stream_sha256(source)
    if checksum!=expected_sha256 or before[2]!=expected_bytes:raise ValueError(f'NPZ cache integrity mismatch: {target}')
    value=np.load(target,mmap_mode='r',allow_pickle=False)
    record=dict(sha256=checksum,bytes=before[2],shape=list(value.shape),dtype=np.lib.format.dtype_to_descr(value.dtype))
    if _file_signature(target)!=before:raise ValueError('NPZ cache member changed during verification')
    # Structured dtype descriptors contain tuples; use the exact JSON form.
    return json.loads(json.dumps(record)),before


def _publish_integrity(path,document):
    descriptor,temp=tempfile.mkstemp(prefix='integrity.',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(descriptor,'w') as stream:
            json.dump(document,stream,sort_keys=True);stream.write('\n');stream.flush();os.fsync(stream.fileno())
        os.replace(temp,path)
    finally:
        if os.path.exists(temp):os.unlink(temp)


def immutable_npz_arrays(path,cache_dir=None):
    """Source-certified numeric memmaps; bounded extraction and cache validation.

    Legacy caches are checked against actual ZIP bytes before certification.
    Repeated reads reuse only process-local verified signatures including inode
    and ctime; restoring mtime cannot conceal edits. Corruption fails closed.
    """
    from .inventory import sha256
    path=Path(path).resolve();source_signature=_file_signature(path);checksum=sha256(path)
    cache=Path(cache_dir or path.parent/'.doublemdp_mmap')/checksum
    cache.mkdir(parents=True,exist_ok=True);manifest=cache/'integrity.json'
    key=(str(cache.resolve()),checksum)
    with (cache/'.extract.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if manifest.is_symlink():raise ValueError('NPZ cache integrity manifest must not be a symlink')
        trusted=_VERIFIED_NPZ_CACHES.get(key)
        signature=_file_signature(manifest) if manifest.exists() else None
        stored=trusted['document'] if trusted and signature==trusted['manifest'] else json.loads(manifest.read_text()) if signature else None
        if trusted and stored is not None and stored!=trusted['document']:
            raise ValueError('NPZ cache integrity manifest changed')
        with zipfile.ZipFile(path) as archive:
            members=[name for name in archive.namelist() if name.endswith('.npy')]
            if len(members)!=len(set(members)) or any(Path(name).name!=name for name in members):
                raise ValueError('Duplicate/nested/unsafe NPZ member')
            records={};signatures={}
            for member in members:
                target=cache/member;size=archive.getinfo(member).file_size
                previous=trusted['document']['members'].get(member) if trusted else None
                if not target.exists():expected=_extract_npy(archive,member,target)
                elif previous:expected=previous['sha256']
                else:
                    with archive.open(member) as source:expected=_stream_sha256(source)
                if target.is_symlink():raise ValueError('NPZ cache member must not be a symlink')
                current=_file_signature(target)
                if previous and current==trusted['members'].get(member):record=previous
                else:record,current=_certify_npy(target,expected,size)
                if previous and record!=previous:raise ValueError('NPZ cache certified member identity changed')
                records[member]=record;signatures[member]=current
        document=dict(format=1,source_sha256=checksum,members=records)
        if stored is not None and stored!=document:raise ValueError('NPZ cache manifest does not match the source archive')
        if _file_signature(path)!=source_signature:raise ValueError('Source NPZ changed during cache verification')
        if stored is None:_publish_integrity(manifest,document)
        arrays={Path(name).stem:np.load(cache/name,mmap_mode='r',allow_pickle=False) for name in members}
        if any(_file_signature(cache/name)!=signatures[name] for name in members):raise ValueError('NPZ cache member changed while opening memmaps')
        _VERIFIED_NPZ_CACHES[key]=dict(document=document,members=signatures,manifest=_file_signature(manifest))
    # Integrity evidence is adjacent to the memmaps. Stable source metadata keeps
    # existing checkpoints compatible when their actual numeric bytes match.
    return arrays,{'path':str(path),'sha256':checksum,'bytes':source_signature[2],'mmap_cache':str(cache)}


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
