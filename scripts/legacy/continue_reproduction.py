#!/usr/bin/env python
"""Supervise an immutable queue on allocated GPUs after its named gate jobs."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from doublemdp.logging import write_json
from doublemdp.readiness import DatasetReadiness
from doublemdp.sweep import (connect, exclusive_lock, process_alive, status,
                            recover_orphans, refresh_readiness)


def worker_matches(pid, queue, gpu):
    """Adopt only a live worker for this exact queue and physical GPU."""
    if not process_alive(pid):
        return False
    try:
        argv=Path(f'/proc/{pid}/cmdline').read_bytes().decode().split('\0')
        module=argv.index('-m')
        if argv[module+1:module+3] != ['doublemdp.sweep','work']:
            return False
        found_queue=Path(argv[argv.index('--queue')+1])
        if not found_queue.is_absolute():
            found_queue=Path(f'/proc/{pid}/cwd').resolve()/found_queue
        return found_queue.resolve()==Path(queue).resolve() and argv[argv.index('--gpu')+1]==str(gpu)
    except (OSError, ValueError, IndexError):
        return False


def idle(gpu):
    try:
        result=subprocess.run(['nvidia-smi','-i',str(gpu),'--query-compute-apps=pid',
                               '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10)
        return result.returncode==0 and not result.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return False


def shared_capacity(gpu,min_free_memory_mb=8192,max_utilization=40):
    """Admission only; never signals or changes another GPU user's process."""
    try:
        result=subprocess.run(['nvidia-smi','-i',str(gpu),
            '--query-gpu=memory.free,utilization.gpu','--format=csv,noheader,nounits'],
            capture_output=True,text=True,timeout=10)
        if result.returncode:return {'available':False,'reason':'GPU query failed'}
        free,utilization=(int(value.strip()) for value in result.stdout.strip().split(','))
        return dict(available=free>=min_free_memory_mb and utilization<=max_utilization,
                    free_memory_mb=free,utilization_percent=utilization)
    except (OSError,subprocess.TimeoutExpired,ValueError):
        return {'available':False,'reason':'GPU capacity unavailable'}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--queue',required=True)
    parser.add_argument('--gpus',required=True,help='Comma-separated GPU IDs explicitly allocated to this project')
    parser.add_argument('--output',required=True)
    parser.add_argument('--python',default=sys.executable)
    parser.add_argument('--worker-root',type=Path,default=Path(__file__).resolve().parents[2],
                        help='Frozen checkout for worker and trainer imports')
    parser.add_argument('--share-gpus',action='store_true',help='Use spare capacity on explicitly allocated shared GPUs')
    parser.add_argument('--min-free-memory-mb',type=int,default=8192)
    parser.add_argument('--max-utilization',type=int,default=40)
    parser.add_argument('--gate-jobs',nargs='*',default=None,
                        help='Completed queue job IDs required before workers start; defaults to legacy RQL representatives')
    args=parser.parse_args(argv)
    args.worker_root=args.worker_root.resolve()
    if not (args.worker_root/'doublemdp/train.py').is_file():parser.error('--worker-root must contain the training checkout')
    if args.min_free_memory_mb<=0 or not 0<=args.max_utilization<=100:parser.error('Invalid GPU admission thresholds')
    output=Path(args.output); output.mkdir(parents=True,exist_ok=True)
    queue=Path(args.queue).resolve()
    lease=exclusive_lock(queue.with_name(queue.name+'.supervisor.lock'))
    if lease is None:
        raise SystemExit('Another supervisor owns this queue')
    snapshot=output/'supervisor.json'
    previous=json.loads(snapshot.read_text()) if snapshot.exists() else {}
    # Also detect the older supervisor version which did not acquire a lease.
    if previous.get('pid')!=os.getpid() and process_alive(previous.get('pid')):
        lease.close()
        raise SystemExit('Recorded supervisor is still alive; refusing duplicate workers')
    db=connect(queue); workers={}; children={}; streams={}
    for gpu,pid in previous.get('workers',{}).items():
        if worker_matches(pid,queue,gpu):
            workers[gpu]=pid
    stopping=False; detach=False
    def stop(sig,frame):
        nonlocal stopping,detach
        stopping=True; detach=sig==signal.SIGHUP
        if not detach:
            for gpu,pid in list(workers.items()):
                if worker_matches(pid,queue,gpu):
                    try: os.kill(pid,signal.SIGTERM)
                    except ProcessLookupError: pass
    for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):
        signal.signal(sig,stop)
    representatives=args.gate_jobs if args.gate_jobs is not None else [
        'rql_antmaze-large-navigate-singletask-task1-v0_official_code_seed0',
        'rql_scene-play-singletask-task2-v0_official_code_seed0']
    checker=DatasetReadiness()
    try:
        while not stopping:
            for gpu,pid in list(workers.items()):
                if gpu in children:
                    children[gpu].poll()  # Reap owned zombies before /proc checks.
                if not worker_matches(pid,queue,gpu):
                    workers.pop(gpu); children.pop(gpu,None)
                    if gpu in streams: streams.pop(gpu).close()
            recovery=recover_orphans(db,protected_gpus=set(workers))
            # Existing workers are preserved. Only pending/blocked rows may
            # change, and compare-and-swap protects a simultaneous live claim.
            refresh_readiness(db,checker)
            placeholders=','.join('?' for _ in representatives)
            rows={r['id']:dict(r) for r in db.execute(f'SELECT id,status FROM jobs WHERE id IN ({placeholders})',representatives)} if representatives else {}
            ready=all(rows.get(name,{}).get('status')=='complete' for name in representatives)
            live_gpus={str(r['gpu']) for r in db.execute("SELECT gpu,pid FROM jobs WHERE status='running'")
                       if process_alive(r['pid'])}
            admission={}
            if ready and not stopping:
                for gpu in dict.fromkeys(args.gpus.split(',')):
                    pending=db.execute("SELECT count(*) FROM jobs WHERE status='pending'").fetchone()[0]
                    if not pending or gpu in workers or gpu in live_gpus:continue
                    capacity=shared_capacity(gpu,args.min_free_memory_mb,args.max_utilization) if args.share_gpus else {'available':idle(gpu)}
                    admission[gpu]=capacity
                    if capacity['available']:
                        stream=(output/f'worker_gpu{gpu}.log').open('a'); streams[gpu]=stream
                        command=[args.python,'-m','doublemdp.sweep','work','--queue',str(queue),'--gpu',gpu]
                        child=subprocess.Popen(command,cwd=args.worker_root,stdout=stream,stderr=subprocess.STDOUT,
                            env={**os.environ,'PYTHONPATH':str(args.worker_root)})
                        children[gpu]=child; workers[gpu]=child.pid
                        with (output/'resource_admissions.jsonl').open('a') as evidence:
                            evidence.write(json.dumps(dict(time=time.time(),gpu=gpu,pid=child.pid,shared=args.share_gpus,capacity=capacity,worker_root=str(args.worker_root)))+'\n')
            counts={r[0]:r[1] for r in db.execute('SELECT status,count(*) FROM jobs GROUP BY status')}
            write_json(snapshot,{'pid':os.getpid(),'representatives_complete':ready,'gate_jobs':representatives,'counts':counts,
                'workers':workers,'updated_unix':time.time(),'orphan_recovery':recovery,
                'worker_root':str(args.worker_root),'gpu_admission':admission,
                'resource_policy':dict(shared=args.share_gpus,min_free_memory_mb=args.min_free_memory_mb,max_utilization=args.max_utilization,
                    timing_limit='Shared GPU wall time includes uncontrolled concurrent workloads' if args.share_gpus else 'Admit only idle GPUs; later external workloads may still change contention'),
                'resume_command':[args.python,str(Path(__file__).resolve()),'--queue',str(queue),
                                  '--gpus',args.gpus,'--output',str(output),'--worker-root',str(args.worker_root),
                                  *(['--share-gpus','--min-free-memory-mb',str(args.min_free_memory_mb),'--max-utilization',str(args.max_utilization)] if args.share_gpus else []),
                                  '--gate-jobs',*representatives],
                'policy':'Final source-budget representatives unlock remaining jobs. Dataset bytes are verified before queue release. Failed algorithms require inspection. Only verified orphan checkpoints recover automatically; SIGHUP detaches and preserves workers.'})
            write_json(output/'queue_status.json',status(db))
            if counts.get('complete',0)==sum(counts.values()): break
            if ready and not workers and not counts.get('pending',0) and not counts.get('blocked',0): break
            for _ in range(30):
                if stopping: break
                time.sleep(1)
    finally:
        if stopping and not detach:
            for child in children.values(): child.wait()
        for stream in streams.values(): stream.close()
        db.close(); lease.close()


if __name__=='__main__':
    main()
