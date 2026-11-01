"""Lossless numeric packing for explicitly labeled image ports.

Only declared policy inputs are packed. Learned encoders live inside each
network and train with its own loss/optimizer; packing itself fits nothing.
"""
import numpy as np


def observation_spec(observations):
    if not isinstance(observations,dict):return None
    if set(observations)-{'pixels','state'} or 'pixels' not in observations:
        raise ValueError("Image observation contract is {'pixels': HWC uint8, 'state': optional legitimate vector}.")
    pixels=np.asarray(observations['pixels']);shape=pixels.shape[-3:]
    if pixels.ndim not in (3,4):raise ValueError('Pixels must be HWC or batch HWC.')
    if pixels.dtype!=np.uint8:raise ValueError('Image ports require raw uint8 pixels; scaling is done exactly once inside the encoder.')
    state=np.asarray(observations.get('state',np.zeros(0,np.float32)))
    return dict(pixels=tuple(shape),state_dim=state.shape[-1],features=64,channels=(16,32,32))


def pack_observations(observations):
    if isinstance(observations,dict):
        spec=observation_spec(observations);p=np.asarray(observations['pixels'])
        if p.ndim==3:p=p[None]
        pieces=[p.reshape(len(p),-1).astype(np.float32)]
        if spec['state_dim']:
            state=np.asarray(observations['state'],dtype=np.float32).reshape(len(p),-1)
            pieces.append(state)
        return np.concatenate(pieces,axis=-1)
    obs=np.asarray(observations,dtype=np.float32)
    if obs.ndim==1:obs=obs[None]
    if obs.ndim!=2:raise ValueError('State observations must be rank2; images use the explicit dict contract.')
    return obs


def blank_observations(shape,spec):
    if spec is None:return np.zeros((1,*shape),np.float32)
    value={'pixels':np.zeros((1,*spec['pixels']),np.uint8)}
    if spec['state_dim']:value['state']=np.zeros((1,spec['state_dim']),np.float32)
    return value
