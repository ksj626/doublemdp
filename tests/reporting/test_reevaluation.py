"""Reevaluation preserves original evidence and is displayed separately."""
import json
from pathlib import Path

import pytest

from doublemdp.evaluation.checkpoints import evaluate_checkpoint
from doublemdp.reporting.run import report_run


def test_reevaluation_has_separate_artifacts_and_score(tmp_path, monkeypatch):
    import doublemdp.evaluate as evaluation
    original = tmp_path / 'run'
    original.mkdir()
    config = dict(method='bc', seed=0, env='bandit3d', output=str(original),
                  eval_episodes=30, evaluation_seed=17, steps=10)
    (original / 'config.json').write_text(json.dumps(config))
    artifact = original / 'evaluation/step_000000010.json'
    artifact.parent.mkdir()
    artifact.write_text('{"metrics":{"return_mean":1}}')
    before = artifact.read_bytes()
    monkeypatch.setattr(evaluation, 'load_run', lambda _: (object(), config, {},
        {'step': 10, 'artifact_identity': {'sha256': 'checkpoint-identity'}}))

    def evaluate(agent, effective, metadata, step):
        target = Path(effective['output']) / 'evaluation/step_000000010.json'
        target.parent.mkdir()
        target.write_text('{"metrics":{"return_mean":2}}')
        return {'return_mean': 2.}

    monkeypatch.setattr(evaluation, 'evaluate_agent', evaluate)
    destination = original / 'reevaluations/0001'
    record = evaluate_checkpoint(original / 'checkpoint.pkl', destination, episodes=5, seed=23)
    assert artifact.read_bytes() == before
    assert config['output'] == str(original) and config['eval_episodes'] == 30
    assert record['requested_episodes'] == 5 and record['evaluation_seed'] == 23
    with pytest.raises(FileExistsError):
        evaluate_checkpoint(original / 'checkpoint.pkl', destination)
    report = report_run(original)
    assert 'Latest separate checkpoint reevaluations' in report.read_text()
    import csv
    result = next(csv.DictReader((report.parent / 'results.csv').open()))
    assert result['final_score'] == ''
    assert float(result['latest_reevaluation_score']) == 2.
    assert (report.parent / 'reevaluations.csv').is_file()
