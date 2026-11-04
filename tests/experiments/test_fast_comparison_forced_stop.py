"""A blocked evaluation in a separate session must respect the launcher cap."""
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import time


from doublemdp.experiments import launcher


def test_deadline_kills_term_ignoring_trainer_and_isolated_simulator(tmp_path, monkeypatch):
    source = tmp_path / 'source'
    source.mkdir()
    executable = tmp_path / 'fake_python'
    executable.write_text(f'''#!{sys.executable}
import json, os, signal, subprocess, sys, time
from pathlib import Path
if sys.argv[1:]==['-m','pip','freeze']:
    print('fake-runtime==1')
    raise SystemExit
signal.signal(signal.SIGTERM, signal.SIG_IGN)
if sys.argv[1:]==['--isolated-child']:
    time.sleep(60)
    raise SystemExit
config=json.loads(Path(sys.argv[sys.argv.index('--config')+1]).read_text())
output=Path(config['output'])
child=subprocess.Popen([sys.executable,__file__,'--isolated-child'],start_new_session=True)
def record(pid):
    parts=Path(f'/proc/{{pid}}/stat').read_text().rsplit(')',1)[1].split()
    return {{'pid':pid,'ppid':int(parts[1]),'start_ticks':parts[19]}}
(output/'observed_processes.json').write_text(json.dumps([record(os.getpid()),record(child.pid)]))
(output/'status.json').write_text(json.dumps({{'status':'running','step':5,'pid':os.getpid()}}))
time.sleep(60)
''')
    executable.chmod(0o755)
    output = tmp_path / 'run'
    config = tmp_path / 'config.json'
    launcher.write_json(config, dict(output=str(output), method='bc', seed=0, steps=100))
    plan = tmp_path / 'plan.json'
    launcher.write_json(plan, dict(source_root=str(source), jobs=[dict(
        id='blocked_evaluation', method='bc', task='toy:test', seed=0, suite='toy',
        config_path=str(config), output=str(output), interpreter=str(executable))]))
    real_check_output = launcher.subprocess.check_output

    def check_output(command, **kwargs):
        return '0\n' if command[0] == 'nvidia-smi' else real_check_output(command, **kwargs)

    monkeypatch.setattr(launcher.subprocess, 'check_output', check_output)
    monkeypatch.setattr(launcher, 'freeze_source', lambda *args: source)
    monkeypatch.setattr(launcher, 'report', lambda *args: 0)
    started = time.monotonic()
    observed = []
    try:
        result = launcher.main(['--plan', str(plan), '--gpus', '0', '--hours', '.0018',
                                '--grace-seconds', '2'])
        observed = launcher.read_json(output / 'observed_processes.json')
        state = launcher.read_json(tmp_path / 'launcher_status.json')
        row = state['jobs']['blocked_evaluation']
        assert result == 2 and state['state'] == 'time_limited'
        assert row['state'] == 'time_limited' and row['forced_stop'] is True
        assert row['returncode'] == -signal.SIGKILL
        assert len(observed) == 2
        recorded = {(r['pid'], r['start_ticks']) for r in row['owned_processes']}
        assert all((r['pid'], r['start_ticks']) in recorded for r in observed)
        assert not any(launcher.is_same_process(record) for record in observed)
        # The worker sleeps 60s. Allow ordinary polling/preflight overhead while
        # proving the evaluation cannot hold the launcher until that sleep ends.
        assert time.monotonic() - started < 20
    finally:
        if not observed:
            observed = launcher.read_json(output / 'observed_processes.json', [])
        for record in observed:
            launcher.signal_record(record, signal.SIGKILL)
