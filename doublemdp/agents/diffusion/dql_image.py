"""Trainable observation encoders for the explicitly new DQL image port."""
import numpy as np
import torch
from torch import nn


class ImageEncoder(nn.Module):
    def __init__(self,spec):
        super().__init__();self.spec=spec;self.pixel_count=int(np.prod(spec['pixels']))
        self.convs=nn.Sequential(nn.Conv2d(spec['pixels'][-1],16,3,2,1),nn.ReLU(),
          nn.Conv2d(16,32,3,2,1),nn.ReLU(),nn.Conv2d(32,32,3,2,1),nn.ReLU())
        with torch.no_grad():size=self.convs(torch.zeros(1,spec['pixels'][-1],*spec['pixels'][:2])).numel()
        self.project=nn.Sequential(nn.Flatten(),nn.Linear(size,spec['features']),nn.LayerNorm(spec['features']),nn.Tanh())
    def forward(self,packed):
        pixels=packed[:,:self.pixel_count].reshape(-1,*self.spec['pixels']).permute(0,3,1,2)/255.
        features=self.project(self.convs(pixels))
        return torch.cat((features,packed[:,self.pixel_count:]),dim=-1) if self.spec['state_dim'] else features


class EncodedDenoiser(nn.Module):
    def __init__(self,base,spec):super().__init__();self.encoder=ImageEncoder(spec);self.base=base
    def forward(self,x,time,state):return self.base(x,time,self.encoder(state))


class EncodedCritic(nn.Module):
    def __init__(self,base,spec):super().__init__();self.encoder=ImageEncoder(spec);self.base=base
    def forward(self,state,actions):return self.base(self.encoder(state),actions)
    def q1(self,state,actions):return self.base.q1(self.encoder(state),actions)
    def q_min(self,state,actions):
        one,two=self(state,actions);return torch.minimum(one,two)
