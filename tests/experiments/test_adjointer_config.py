"""Custom identity retains RQL settings without borrowing published scores."""
import pytest

from doublemdp.registry import method_spec, resolved_agent_config
from doublemdp.experiments.configuration import resolve_config
from doublemdp.experiments.planning import resolved_configuration


@pytest.mark.parametrize('task', [
    'toy:navigation3d', 'toy:bandit3d',
    'ogbench:antmaze-large-navigate-singletask-task1-v0',
    'ogbench:scene-play-singletask-task1-v0',
])
@pytest.mark.parametrize('profile', ['controlled_comparison', 'native_reproduction'])
def test_all_base_task_hyperparameters_and_protocol_are_inherited(task, profile):
    base = resolve_config('rql', task, profile)['config']
    custom = resolve_config('adjointer', task, profile)['config']
    assert custom['agent'] == {**base['agent'], 'agent_name': 'adjointer'}
    assert custom['protocol'] == base['protocol']
    assert custom['data_options'] == base['data_options']
    assert custom['reference']['score'] is None
    assert 'custom' in custom['metadata']['source_variant']
    assert custom['metadata']['source_commit'] is None
    assert custom['entry_point'].endswith(':AdjointerAgent')


def test_shared_chunk_cli_and_inherited_specs_remain_independent():
    cfg = resolved_configuration('adjointer', 'toy:navigation3d',
        settings=[('agent.flow_steps', 8)], action_chunk_length=5)['config']
    assert cfg['agent']['h'] == 1 and cfg['agent']['flow_steps'] == 8
    assert cfg['action_chunk_port']['horizon'] == 5
    assert cfg['agent']['discount'] == pytest.approx(.99**5)
    custom = method_spec('adjointer')
    custom['agent']['alpha'] = 999
    assert method_spec('rql')['agent']['alpha'] == method_spec('adjointer')['agent']['alpha'] == 1
    task = 'scene-play-singletask-task1-v0'
    assert resolved_agent_config('adjointer', {}, task) == {
        **resolved_agent_config('rql', {}, task), 'agent_name': 'adjointer'}
