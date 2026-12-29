"""Deployable image-only imitation policy. No simulator state or maps required."""
import argparse
from collections import deque
import cv2
import numpy as np
import torch
from torch import nn

class StudentNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(4,32,8,4),nn.ReLU(),nn.Conv2d(32,64,4,2),nn.ReLU(),
            nn.Conv2d(64,64,3),nn.ReLU(),nn.Flatten(),nn.Linear(3136,256),nn.ReLU(),
            nn.Linear(256,128),nn.ReLU(),nn.Linear(128,2),nn.Tanh())
    def forward(self,images):return self.net(images.float()/255.)

class StudentAgent:
    def __init__(self,path):
        self.model=StudentNet().eval()
        self.model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        self.frames=deque(maxlen=4);self.steps=0;self.action=None
        with torch.no_grad():self.model(torch.zeros(1,4,84,84))
    def act(self,observation):
        obs=np.asarray(observation,dtype=np.uint8)
        if obs.shape!=(3,128,128):raise ValueError(f'Unexpected official observation shape: {obs.shape}')
        if self.steps%4==0:
            frame=cv2.resize(cv2.cvtColor(obs.transpose(1,2,0),cv2.COLOR_RGB2GRAY),(84,84),interpolation=cv2.INTER_AREA)
            if not self.frames:self.frames.extend([frame.copy() for _ in range(4)])
            else:self.frames.append(frame)
            with torch.no_grad():self.action=self.model(torch.as_tensor(np.stack(self.frames)[None])).numpy()[0]
        self.steps+=1
        return self.action.copy()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',required=True)
    dest=p.add_mutually_exclusive_group(required=True);dest.add_argument('--code');dest.add_argument('--url')
    args=p.parse_args();torch.set_num_threads(2)
    from client_demo_official import connect
    connect(StudentAgent(args.model),args.code or args.url)
