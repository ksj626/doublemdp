"""Exact active-code snapshots, independent of training data and external sources."""
from __future__ import annotations
import fcntl
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parents[2]
DIRECTORIES=('doublemdp','scripts','tests','configs','environments')
SUFFIXES={'.py','.json','.yaml','.yml','.toml','.txt','.sh','.lock'}
PROJECT_FILES=('pyproject.toml','setup.py','setup.cfg','requirements.txt','requirements.lock','environment.yml','environment.yaml')
SENSITIVE=('credential','secret','password','private_key','access_token','api_key')


def _files(root):
    paths=[]
    for directory in DIRECTORIES:
        base=root/directory
        if not base.exists():continue
        for path in base.rglob('*'):
            relative=path.relative_to(root)
            if path.suffix not in SUFFIXES or not path.is_file() or path.is_symlink():continue
            if any(part.startswith('.') or part=='__pycache__' for part in relative.parts):continue
            if any(marker in path.name.lower() for marker in SENSITIVE):continue
            # Reject directory symlinks as well as individual-file symlinks.
            if any(parent.is_symlink() for parent in path.parents if parent!=root and root in parent.parents):continue
            paths.append(path)
    paths.extend(root/name for name in PROJECT_FILES if (root/name).is_file() and not (root/name).is_symlink())
    return sorted(set(paths))


def _sha256(path):
    digest=hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda:file.read(1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()


def current_identity(root=None):
    """Hash active code/config/runtime recipes; do not include data or secrets."""
    root=Path(root or ROOT).resolve();records={}
    for path in _files(root):
        records[str(path.relative_to(root))]={'sha256':_sha256(path),'bytes':path.stat().st_size,'mode':path.stat().st_mode&0o777}
    payload=json.dumps(records,sort_keys=True,separators=(',',':')).encode()
    try:
        head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True,stderr=subprocess.DEVNULL).strip()
        dirty=bool(subprocess.check_output(['git','status','--porcelain','--untracked-files=normal'],cwd=root,stderr=subprocess.DEVNULL))
    except (subprocess.CalledProcessError,FileNotFoundError):head=None;dirty=None
    return {'format':1,'git_head':head,'dirty':dirty,'tree_hash':hashlib.sha256(payload).hexdigest(),'files':records,
        'scope':'active package/scripts/tests/configs/environment recipes and packaging files; excludes third_party, outputs, hidden files, credential-like filenames and symlinks',
        'upstream_identity':'separate pinned reference/source manifests; third_party contents excluded from archive',
        'observed_at_utc':datetime.now(timezone.utc).isoformat()}


class _ChangedDuringSnapshot(RuntimeError):pass


def _archive(root,destination,records):
    fd,temp=tempfile.mkstemp(prefix=destination.name+'.',suffix='.tmp',dir=destination.parent);os.close(fd);temp=Path(temp)
    try:
        with temp.open('wb') as raw,gzip.GzipFile(fileobj=raw,mode='wb',filename='',mtime=0) as compressed,tarfile.open(fileobj=compressed,mode='w') as archive:
            for relative,record in records.items():
                content=(root/relative).read_bytes()
                if hashlib.sha256(content).hexdigest()!=record['sha256'] or len(content)!=record['bytes']:raise _ChangedDuringSnapshot(relative)
                info=tarfile.TarInfo(relative);info.size=len(content);info.mode=record['mode'];info.mtime=0;info.uid=info.gid=0;info.uname=info.gname=''
                archive.addfile(info,io.BytesIO(content))
        os.replace(temp,destination)
    finally:
        if temp.exists():temp.unlink()


def _verify_archive(path,records):
    with tarfile.open(path,'r:gz') as archive:
        members=archive.getmembers()
        if {member.name for member in members}!=set(records):raise ValueError('Cached source archive members differ')
        for member in members:
            if not member.isfile():raise ValueError('Source archive contains a non-file member')
            content=archive.extractfile(member).read();record=records[member.name]
            if hashlib.sha256(content).hexdigest()!=record['sha256'] or len(content)!=record['bytes']:raise ValueError('Cached source archive checksum differs')


def snapshot_code(output,*,root=None,cache_dir=None):
    """Publish a verified start snapshot, retrying if active files change mid-read."""
    root=Path(root or ROOT).resolve();output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    cache=Path(cache_dir).resolve() if cache_dir else output.parent/'.code_snapshot_cache';cache.mkdir(parents=True,exist_ok=True)
    for _ in range(3):
        identity=current_identity(root);archive=cache/(identity['tree_hash']+'.tar.gz')
        try:
            with (cache/(identity['tree_hash']+'.lock')).open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                if not archive.exists():_archive(root,archive,identity['files'])
                _verify_archive(archive,identity['files'])
            if current_identity(root)['tree_hash']!=identity['tree_hash']:continue
        except (_ChangedDuringSnapshot,FileNotFoundError):continue
        destination=output/'source_start.tar.gz'
        if destination.exists() and _sha256(destination)!=_sha256(archive):
            raise FileExistsError('Start snapshot already exists with different code; preserve it and record changed end identity')
        if not destination.exists():
            try:os.link(archive,destination)
            except OSError:shutil.copyfile(archive,destination)
        result={**identity,'archive_path':str(destination),'archive_sha256':_sha256(destination),'archive_bytes':destination.stat().st_size,'archive_verified':True}
        target=output/'code_identity.start.json';temporary=target.with_suffix('.json.tmp');temporary.write_text(json.dumps(result,indent=2)+'\n');os.replace(temporary,target)
        return result
    raise RuntimeError('Active source changed repeatedly during start snapshot; retry after edits settle')
