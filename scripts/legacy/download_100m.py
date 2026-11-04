#!/usr/bin/env python
"""Resume all official 100M shards, with a process lock and verifiable progress."""
import argparse
import concurrent.futures
import fcntl
import json
import os
from pathlib import Path
import re
import time
import urllib.request
import numpy as np
from download_dataset import download
from doublemdp.data import file_sha256
from doublemdp.logging import write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('family',choices=['puzzle-4x4','cube-quadruple'])
    p.add_argument('--dataset-dir',default=str(Path.home()/'doublemdp_outputs/datasets/ogbench'))
    p.add_argument('--file-workers',type=int,default=2)
    p.add_argument('--range-workers',type=int,default=4)
    args=p.parse_args()
    if min(args.file_workers,args.range_workers)<1:p.error('worker counts must be positive')
    dataset_dir=Path(args.dataset_dir).expanduser().resolve()
    directory=dataset_dir/(args.family+'-play-100m-v0')
    directory.mkdir(parents=True,exist_ok=True)
    lock=(directory/'download.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit('A downloader already owns this dataset; no duplicate started')
    progress=directory/'download_status.json';started=time.time();completed=[]
    base=f'https://rail.eecs.berkeley.edu/datasets/ogbench/{args.family}-play-100m-v0/'
    def status(state,**extra):
        write_json(progress,dict(status=state,pid=os.getpid(),started_at=started,updated_at=time.time(),
            source=base,completed_verified_files=len(completed),required_files=200,
            file_workers=args.file_workers,range_workers=args.range_workers,**extra))
    try:
        status('listing')
        with urllib.request.urlopen(base,timeout=60) as response:
            names=sorted(set(re.findall(r'href="([^"/]+\.npz)"',response.read().decode())))
        train=[n for n in names if not n.endswith('-val.npz')]
        if len(train)!=100 or len(names)!=200:
            raise RuntimeError('Expected exactly 100 train + 100 validation shards; inspect changed upstream listing')
        def fetch(name):
            download(base+name,directory/name,workers=args.range_workers)
            return name
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.file_workers) as pool:
            pending={pool.submit(fetch,name):name for name in names}
            for future in concurrent.futures.as_completed(pending):
                completed.append(future.result());status('downloading')
        records=[];validation=[]
        for name in names:
            path=directory/name
            with np.load(path,allow_pickle=False) as z:
                transitions=int(np.sum(1-z['terminals']))
            record=dict(path=str(path),transitions=transitions,sha256=file_sha256(path),source=base+name)
            (validation if name.endswith('-val.npz') else records).append(record)
            status('certifying',certified_files=len(records)+len(validation))
        total=sum(r['transitions'] for r in records)
        if total<100_000_000:raise RuntimeError(f'Only {total} processed transitions; refusing 100M label')
        if len({r['sha256'] for r in records})!=100:raise RuntimeError('Training shards contain duplicate content')
        manifest=dict(source=base,total_transitions=total,shards=[r['path'] for r in records],records=records,
            validation_shards=[r['path'] for r in validation],validation_records=validation,
            sampling='sorted cyclic rotation before every 1000th update; source action clipping bypass')
        target=dataset_dir/(args.family+'-100M-shards.json')
        write_json(target,manifest);status('complete',manifest=str(target),total_transitions=total)
        print(target,flush=True)
    except BaseException as error:
        status('interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',error=repr(error));raise
    finally:lock.close()


if __name__=='__main__':main()
