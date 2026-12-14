"""Backend-independent experiment invariants."""
from doublemdp.registry import METHODS, PROTOCOLS, RQL_METHODS


def validate_config(config):
    method = config.get('method', 'rql')
    if method not in METHODS: raise ValueError(f'Unknown method {method}')
    from doublemdp.agents.common.target_learning import options as target_options
    target_options(config.get('agent', {}))
    from doublemdp.experiments.dataset_size import options as subset_options
    subset = subset_options(config)
    if subset['percent'] < 100 and (str(config.get('data', {}).get('protocol', '')).startswith('goal_conditioned')
                                  or config.get('protocol', {}).get('goal_conditioning')):
        raise ValueError('Dataset subsampling requires fixed rewards; select an OGBench singletask task')
    visualization = config.get('visualization', {})
    if not isinstance(visualization, dict):
        raise ValueError('visualization must be a mapping')
    if 'pointmaze' in visualization:
        from doublemdp.visualization.pointmaze import options as pointmaze_options
        pointmaze_options(config)
    diagnostics = config.get('diagnostics', {})
    if not isinstance(diagnostics, dict) or set(diagnostics)-{'enabled','batch_size','seed','interval'}:
        raise ValueError('diagnostics accepts enabled, batch_size, seed, interval')
    if type(diagnostics.get('enabled', True)) is not bool:
        raise ValueError('diagnostics.enabled must be boolean')
    for key in ('batch_size', 'interval'):
        value = diagnostics.get(key, 1)
        if key == 'interval' and value is None:
            continue
        if type(value) is not int or value < 1:
            raise ValueError(f'diagnostics.{key} must be a positive integer')
    if type(diagnostics.get('seed', 1729)) is not int or diagnostics.get('seed', 1729) < 0:
        raise ValueError('diagnostics.seed must be a nonnegative integer')
    chunk = config.get('action_chunk_port')
    if chunk:
        if config.get('profile') != 'controlled_comparison' or chunk.get('name') != 'common_flat_smdp_v1':
            raise ValueError('Action chunk port requires its explicit controlled comparison identity')
        if type(chunk.get('horizon')) is not int or chunk['horizon'] < 2 or not 0 < chunk.get('primitive_discount', 0) <= 1:
            raise ValueError('Invalid common action-chunk specification')
        if config.get('env') in ('bandit', 'bandit3d'):
            raise ValueError('One-step bandits must remain H1')
        if config['agent'].get('h', 1) != 1 or config['agent'].get('horizon_length', 1) != 1:
            raise ValueError('Common flattened port requires H1 base kernels; deployment horizon is separate')
    if config.get('steps', 1) < 1: raise ValueError('steps must be positive')
    if config.get('batch_size', 1) < 1: raise ValueError('batch_size must be positive')
    if not chunk and method in RQL_METHODS and config.get('agent', {}).get('h', 1) != 1:
        if config.get('profile') == 'controlled_comparison' or config.get('protocol', {}).get('sampling', '').startswith('common_uniform'):
            raise ValueError('Common RQL sampling requires H1 kernels; use action_chunk_length for joint action chunks')
    if config.get('eval_episodes', 1) < 1: raise ValueError('eval_episodes must be positive')
    if any(config.get(k, 1) <= 0 for k in ('eval_interval', 'save_interval', 'log_interval')):
        raise ValueError('Evaluation, save and logging intervals must be positive')
    if not config.get('strict_offline', True): raise ValueError('The offline harness only supports strict_offline=True')
    if 'preprocessing_profile' in config and config['preprocessing_profile'] not in PROTOCOLS:
        raise ValueError(f"Unknown preprocessing_profile: {config['preprocessing_profile']}")
    profile = config.get('profile', 'toy_diagnostic')
    if profile in ('official_code', 'paper_budget') and config.get('env') in ('bandit', 'maze'):
        raise ValueError('Proposed toy diagnostics must use a distinct toy_diagnostic profile')
    if 'singletask' in config.get('env', '') and method == 'bdpo' and profile not in ('ogbench_port', *PROTOCOLS):
        raise ValueError('BDPO-on-OGBench is a new benchmark port; set profile=ogbench_port')
    adapter = config.get('rql_sequence_adapter', 'official')
    legacy_adapter = method in RQL_METHODS and config.get('env') == 'maze' and profile == 'toy_diagnostic'
    if adapter != 'official' and not (adapter == 'transition_h1' and (legacy_adapter or profile == 'controlled_comparison')):
        raise ValueError('The transition_h1 sequence adapter is restricted to explicit diagnostic/controlled profiles')
    if method == 'bdpo' and config.get('agent', {}).get('critic', {}).get('q_target') == 'mean':
        if 'stable_zero_rho' not in profile and config.get('numerical_variant') != 'stable_zero_rho':
            raise ValueError('The direct-mean numerical correction requires an explicit stable_zero_rho profile')
    large = any(x in config.get('env', '') for x in ('puzzle-4x4', 'cube-quadruple'))
    if large and profile in ('official_code', 'paper_budget') and not config.get('shard_manifest'):
        raise ValueError('100M task requires a verified shard_manifest; local reduced-data overrides are not permitted')
    if config.get('protocol', {}).get('training_environment_interactions', 0) != 0:
        raise ValueError('All optimization must use fixed offline numeric data')

