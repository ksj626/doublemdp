import json
from doublemdp.sweep import connect,enqueue,claim,status


def test_queue_claim_is_exclusive_and_preserves_pending(tmp_path):
    db=connect(tmp_path/"queue.db")
    for i in range(3):
        enqueue(db,str(i),{"output":str(tmp_path/str(i))},priority=3-i)
    assert claim(db,"0")["id"]=="2"
    second=connect(tmp_path/"queue.db")
    assert claim(second,"1")["id"]=="1"
    records=status(db)
    assert [r["status"] for r in records]==["running","running","pending"]


def test_enqueue_is_idempotent(tmp_path):
    db=connect(tmp_path/"queue.db")
    enqueue(db,"same",{"output":str(tmp_path/"run")})
    enqueue(db,"same",{"output":str(tmp_path/"run")})
    assert len(status(db))==1


def test_live_progress_does_not_confuse_sparse_checkpoints_with_optimizer_updates(tmp_path):
    output=tmp_path/'run';output.mkdir()
    db=connect(tmp_path/'queue.db');enqueue(db,'run',{'output':str(output),'steps':100000})
    claim(db,'2')
    (output/'status.json').write_text(json.dumps(dict(step=1,total_steps=100000,elapsed_seconds=2,evaluation_pending=True)))
    (output/'metrics.jsonl').write_text('\n'.join(json.dumps(row) for row in (
        dict(step=1,phase='evaluation'),dict(step=1000,phase='train'),dict(step=1,phase='evaluation')))+'\n{"step":2000')
    row=status(db)[0]
    assert row['last_status_step']==1 and row['checkpoint_step'] is None
    assert row['step']==row['last_logged_step']==1000
    assert not row['evaluation_pending']
    assert row['resume_command'] is None # A log is not a durable checkpoint.
    assert row['estimated_remaining_seconds']==198
