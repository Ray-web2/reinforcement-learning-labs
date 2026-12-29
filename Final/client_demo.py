"""Validated continuous PPO agent using the official RL 2026 demo transport."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from client_demo_official import connect
from racing_continuous_full_motor import PPO, ContinuousAgent

ROOT=Path(__file__).resolve().parent

class DemoAgent:
    def __init__(self,track):
        folder=ROOT/'demo_models/continuous_full_motor'
        path=folder/f'{track}.zip'
        manifest=json.loads((folder/'recording_manifest.json').read_text())
        if hashlib.sha256(path.read_bytes()).hexdigest()!=manifest['models'][track]['sha256']:
            raise ValueError('Demo model checksum mismatch')
        model=PPO.load(path,device='cpu')
        if getattr(model,'motor_mapping',None)!='full_identity_v1':
            raise ValueError('Model requires a different action mapping')
        # Warm up BEFORE connecting; preserve clean image history and repeat counter.
        model.predict(np.zeros((4,84,84),dtype=np.uint8),deterministic=True)
        self.agent=ContinuousAgent(model)
        print(f'Loaded verified {track} continuous model: {path}',flush=True)

    def act(self,observation):
        obs=np.asarray(observation,dtype=np.uint8)
        if obs.shape!=(3,128,128):raise ValueError(f'Unexpected observation shape: {obs.shape}')
        action,_=self.agent.predict(obs,deterministic=True)
        return action

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--track',required=True,choices=['circle','austria'])
    target=p.add_mutually_exclusive_group()
    target.add_argument('--code');target.add_argument('--url')
    args=p.parse_args();torch.set_num_threads(2)
    server=args.url or args.code or input('Enter demo code: ').strip()
    if not args.url and (len(server)!=5 or not server.isascii() or not server.isalnum()):
        p.error('Demo code must contain five ASCII letters or digits')
    agent=DemoAgent(args.track)
    connect(agent,url=server)
