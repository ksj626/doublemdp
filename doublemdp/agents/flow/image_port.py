"""Explicit new image port; losses, target updates and optimizers stay native.

The original classmethod's bytecode is called with only ModuleDict replaced in
its private globals. This avoids process-global monkeypatches and wraps each
network before initialization. Every online/target network therefore owns its
own trainable encoder and follows the source's exact target update schedule.
"""
import types
import numpy as np
from doublemdp.agents.simple._image import with_encoder
from doublemdp.agents.simple._observations import observation_spec, pack_observations, blank_observations
from .flax_utils import ModuleDict


def native_create_with_encoders(native_cls,seed,observations,actions,config,spec=None):
    original=native_cls.create.__func__
    def encoded_modules(modules):
        return ModuleDict({name:with_encoder(module,spec) for name,module in modules.items()})
    globals_copy=dict(original.__globals__)
    if spec is not None:
        globals_copy['ModuleDict']=encoded_modules
    if config.get('inner_hidden_dims') is not None:
        # Q-Flow's paper specifies a separate inner width on D4RL, while the
        # public constructor ties it to value_hidden_dims. This explicit
        # architecture option leaves the native losses/update code unchanged.
        critic_class=globals_copy['TimeConditionedCritic']
        def inner_critic(**kwargs):
            kwargs['hidden_dims']=tuple(config['inner_hidden_dims'])
            return critic_class(**kwargs)
        globals_copy['TimeConditionedCritic']=inner_critic
    create=types.FunctionType(original.__code__,globals_copy,original.__name__,original.__defaults__,original.__closure__)
    return create(native_cls,seed,observations,actions,config)


def pack_image(observations,spec):
    if not isinstance(observations,dict):
        raise ValueError('Image-port policy requires declared pixels/state observations, not privileged flat states')
    if set(observations)-{'pixels','state'} or 'pixels' not in observations:
        raise ValueError('Only pixels and optional legitimate state are policy inputs')
    pixels=np.asarray(observations['pixels']);shape=tuple(spec['pixels'])
    if pixels.dtype!=np.uint8 or tuple(pixels.shape[-3:])!=shape:
        raise ValueError('Pixel dtype/shape differs from image-port checkpoint')
    leading=pixels.shape[:-3];flat={'pixels':pixels.reshape((-1,)+shape)}
    state_dim=spec['state_dim']
    if state_dim:
        if 'state' not in observations or np.shape(observations['state'])!=leading+(state_dim,):
            raise ValueError('Legitimate state shape differs from image-port checkpoint')
        flat['state']=np.asarray(observations['state']).reshape(-1,state_dim)
    elif 'state' in observations and np.size(observations['state']):
        raise ValueError('Unexpected additional state in pixel-only policy')
    return pack_observations(flat).reshape(leading+(-1,))


def native_pixels(observations,spec):
    """Transparent dictionary adapter for source-native pixel-only IMPALA."""
    if not isinstance(observations,dict) or set(observations)-{'pixels','state'}:
        raise ValueError('Native pixel dictionary accepts pixels and no additional policy state')
    if 'state' in observations and np.size(observations['state']):
        raise ValueError('Native pixel-only encoder cannot discard legitimate state')
    pixels=np.asarray(observations['pixels'])
    if pixels.dtype!=np.uint8 or tuple(pixels.shape[-3:])!=tuple(spec['pixels']):
        raise ValueError('Native pixel dtype/shape differs from checkpoint')
    return pixels
