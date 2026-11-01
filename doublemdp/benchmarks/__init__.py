"""Registry-derived benchmark data and isolated evaluation adapters."""
from .inventory import inventory,resolve
from .common import policy_observation


def load(spec,*,path,**kwargs):
    spec=resolve(spec)
    if spec["benchmark"]=="ogbench":
        from .ogbench import OGBenchSource,ShardedOGBenchSource
        return (ShardedOGBenchSource if spec["shards"]>1 else OGBenchSource)(spec,path,**kwargs)
    from .hdf5 import D4RLSource,RobomimicSource
    return (D4RLSource if spec["benchmark"]=="d4rl" else RobomimicSource)(spec,path,**kwargs)


def make_eval_env(spec,**kwargs):
    spec=resolve(spec)
    if spec["benchmark"]=="ogbench":
        from .ogbench import make_eval_env as make
        return make(spec,**kwargs)
    from .bridge import ProcessEnv
    return ProcessEnv(spec,**kwargs)
