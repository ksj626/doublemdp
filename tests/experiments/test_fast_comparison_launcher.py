"""Exercise real subprocess completion, deadline interruption, and safe resume."""
import importlib.util
import json
import os
from pathlib import Path
import sys

import pytest


from doublemdp.experiments import launcher


def fake_study(tmp_path, monkeypatch, *, delay=0):
    source = tmp_path / 'source'
    source.mkdir()
    python = tmp_path / 'fake_python'
    python.write_text(f'''#!{sys.executable}
import json,sys,time,signal
from pathlib import Path
if sys.argv[1:]==['-m','pip','freeze']:
 print('fake-runtime==1');raise SystemExit
config=json.loads(Path(sys.argv[sys.argv.index('--config')+1]).read_text())
out=Path(config['output']);out.mkdir(exist_ok=True)
(out/'config.json').write_text(json.dumps(config))
def stop(*args):
 (out/'checkpoint.pkl').write_bytes(b'fake-checkpoint')
 (out/'status.json').write_text(json.dumps({{'status':'paused','step':1}}))
 raise SystemExit
signal.signal(signal.SIGTERM,stop)
if '--resume' not in sys.argv:time.sleep({delay})
(out/'status.json').write_text(json.dumps({{'status':'complete','step':2}}))
(out/'protocol_evaluation.json').write_text(json.dumps({{'complete':True,'requested_budget':2,'completed_steps':2,'training_seed':0,'aggregates':[{{'metrics':{{'success':0.}}}}]}}))
''')
    python.chmod(0o755)
    config = tmp_path / 'job.json'
    output = tmp_path / 'run'
    launcher.write_json(config, {'output': str(output), 'method': 'bc', 'seed': 0, 'steps': 2})
    plan = tmp_path / 'plan.json'
    launcher.write_json(plan, {'source_root': str(source), 'jobs': [dict(
        id='job', config_path=str(config), output=str(output), method='bc', seed=0,
        task='toy:test', suite='toy', interpreter=str(python))]})
    original = launcher.subprocess.check_output

    def check_output(command, **kwargs):
        if command[0] == 'nvidia-smi':
            return '0\n'
        return original(command, **kwargs)

    monkeypatch.setattr(launcher.subprocess, 'check_output', check_output)
    monkeypatch.setattr(launcher, 'freeze_source', lambda *args: source)
    monkeypatch.setattr(launcher, 'report', lambda *args: 0)
    return plan, output


def test_completion_skip_and_config_change_rejection(tmp_path, monkeypatch):
    plan, output = fake_study(tmp_path, monkeypatch)
    args = ['--plan', str(plan), '--gpus', '0', '--hours', '.01', '--grace-seconds', '1']
    assert launcher.main(args) == 0
    assert launcher.main(args) == 0
    state = launcher.read_json(tmp_path / 'launcher_status.json')
    assert len(state['jobs']['job']['attempts']) == 1
    config = tmp_path / 'job.json'
    changed = launcher.read_json(config)
    changed['extra'] = True
    launcher.write_json(config, changed)
    with pytest.raises(ValueError, match='changed after launch'):
        launcher.main(args)


def test_deadline_checkpoint_and_resume(tmp_path, monkeypatch):
    plan, output = fake_study(tmp_path, monkeypatch, delay=60)
    args = ['--plan', str(plan), '--gpus', '0', '--hours', '.0012', '--grace-seconds', '2']
    assert launcher.main(args) == 2
    state = launcher.read_json(tmp_path / 'launcher_status.json')
    assert state['jobs']['job']['state'] == 'time_limited'
    assert (output / 'checkpoint.pkl').exists()
    assert not launcher.is_same_process(state['jobs']['job']['owned_processes'][0])
    assert launcher.main(['--plan', str(plan), '--gpus', '0', '--hours', '.01', '--grace-seconds', '1']) == 0
    state = launcher.read_json(tmp_path / 'launcher_status.json')
    assert '--resume' in state['jobs']['job']['attempts'][-1]['argv']


def test_missing_completed_artifact_is_not_silently_skipped(tmp_path, monkeypatch):
    plan, output = fake_study(tmp_path, monkeypatch)
    args = ['--plan', str(plan), '--gpus', '0', '--hours', '.01', '--grace-seconds', '1']
    assert launcher.main(args) == 0
    (output / 'protocol_evaluation.json').unlink()
    assert launcher.main(args) == 2
    assert launcher.read_json(tmp_path / 'launcher_status.json')['jobs']['job']['state'] == 'failed'


def test_stop_targets_only_current_identity(tmp_path):
    record = launcher.process_identity(os.getpid())
    assert launcher.is_same_process(record)
    record['start_ticks'] = 'wrong-incarnation'
    assert not launcher.signal_record(record, 15)


def test_cuda_required_and_frozen_effective_config_for_resume(tmp_path):
    job = {'output': str(tmp_path), 'config_path': str(tmp_path / 'requested.json'), 'interpreter': sys.executable}
    command, env = launcher.run_command(job, Path('/frozen'), '7')
    assert env['CUDA_VISIBLE_DEVICES'] == '7' and env['JAX_PLATFORMS'] == 'cuda'
    assert env['PYTHONPATH'] == '/frozen'
    assert env['MUJOCO_GL'] == 'osmesa' and env['PYOPENGL_PLATFORM'] == 'osmesa'
    assert 'LD_LIBRARY_PATH' in env
    (tmp_path / 'checkpoint.pkl').touch()
    command, _ = launcher.run_command(job, Path('/frozen'), '0')
    assert command[command.index('--config') + 1] == str(tmp_path / 'config.json')
    assert command[-2:] == ['--resume', str(tmp_path / 'checkpoint.pkl')]


def test_frozen_source_survives_workspace_edits_and_rejects_tampering(tmp_path):
    active = tmp_path / 'active'
    (active / 'doublemdp').mkdir(parents=True)
    module = active / 'doublemdp' / 'example.py'
    module.write_text('VALUE = 1\n')
    study = tmp_path / 'study'
    study.mkdir()
    frozen = launcher.freeze_source(study, active)
    module.write_text('VALUE = 2\n')
    assert launcher.freeze_source(study, active) == frozen
    assert (frozen / 'doublemdp/example.py').read_text() == 'VALUE = 1\n'
    (frozen / 'doublemdp/example.py').write_text('VALUE = 3\n')
    with pytest.raises(ValueError, match='Frozen source'):
        launcher.freeze_source(study, active)
