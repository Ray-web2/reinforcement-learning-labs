"""Action bounds, reward parity, repeat timing and PPO serialization checks."""
import tempfile
from pathlib import Path
import numpy as np
import gymnasium as gym
import torch
from stable_baselines3 import PPO
from racing_continuous import ContinuousRace,ContinuousAgent,decode,encode
from racing_v2 import VisualRace,ACTIONS
from racing import make_env,close_env

class Fake(gym.Env):
    observation_space=gym.spaces.Box(0,255,(3,128,128),np.uint8)
    action_space=gym.spaces.Box(-1.,1.,(2,),np.float32)
    def __init__(self,collision=False,stall=False):self.collision=collision;self.stall=stall
    def reset(self,**kwargs):
        self.n=0;self.actions=[]
        return np.zeros((3,128,128),np.uint8),dict(lap=1,progress=0)
    def step(self,a):
        self.n+=1;self.actions.append(a.copy())
        return np.zeros((3,128,128),np.uint8),0,False,False,dict(lap=1,
            progress=0 if self.stall else self.n*.001,wall_collision=self.collision and self.n==2)

def main():
    torch.set_num_threads(2)
    for a in ACTIONS:np.testing.assert_allclose(decode(encode(a)),a,atol=1e-7)
    np.testing.assert_allclose(decode([-9,9]),[-.2,1],atol=1e-7)
    for collision,stall in [(False,False),(True,False),(False,True)]:
        a=VisualRace(Fake(collision,stall),training=True);b=ContinuousRace(Fake(collision,stall))
        a.reset();b.reset()
        for _ in range(50):
            ra=a.step(10);rb=b.step(encode(ACTIONS[10]))
            assert ra[1:4]==rb[1:4]
            if ra[2]:break
        np.testing.assert_allclose(a.env.actions,b.env.actions,atol=1e-7)
    class Stub:
        def __init__(self):self.n=0
        def predict(self,o,deterministic=True):self.n+=1;return np.array([.123,.234]),None
    stub=Stub();agent=ContinuousAgent(stub)
    for _ in range(9):agent.predict(np.zeros((3,128,128),np.uint8))
    assert stub.n==3
    for track in ('circle','austria'):
        env=ContinuousRace(make_env(track))
        try:
            model=PPO('CnnPolicy',env,n_steps=32,batch_size=16,n_epochs=1,device='cuda',
                policy_kwargs=dict(features_extractor_kwargs=dict(features_dim=256),net_arch=dict(pi=[128,128],vf=[])))
            model.learn(64)
            with tempfile.TemporaryDirectory() as folder:
                path=Path(folder)/'model.zip';model.save(path);loaded=PPO.load(path,device='cpu')
                obs,_=env.reset();action,_=loaded.predict(obs,deterministic=True)
                assert action.shape==(2,) and np.isfinite(action).all()
                assert loaded.action_space.shape==(2,)
            print(track,'PPO update/save/load passed',flush=True)
        finally:close_env(env)
    print('All continuous interface checks passed',flush=True)

if __name__=='__main__':main()
