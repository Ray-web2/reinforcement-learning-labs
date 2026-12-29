import unittest
import numpy as np
from test_racing import ToyEnv
from racing_v2 import VisualRace, ServerAgent, ACTIONS


class MovingEnv(ToyEnv):
    def reset(self, **kwargs):
        self.n=0
        return super().reset(**kwargs)

    def step(self, action):
        self.n+=1
        self.info['progress']+=.001
        return np.full((3,128,128),self.n%256,np.uint8),0.,False,False,self.info.copy()


class CaptureModel:
    def __init__(self):self.seen=[]
    def predict(self,obs,deterministic=True):
        self.seen.append(obs.copy())
        return 3,None


class Tests(unittest.TestCase):
    def test_server_and_training_frame_history_match(self):
        base=MovingEnv();wrapped=VisualRace(base)
        obs,_=wrapped.reset();model=CaptureModel();agent=ServerAgent(model)
        agent.predict(np.zeros((3,128,128),np.uint8))
        np.testing.assert_array_equal(model.seen[-1],obs)
        for group in range(3):
            obs,*_=wrapped.step(3)
            for i in range(group*4+1,group*4+5):
                action,_=agent.predict(np.full((3,128,128),i,np.uint8))
                np.testing.assert_array_equal(action,ACTIONS[3])
            np.testing.assert_array_equal(model.seen[-1],obs)

    def test_stall_only_ends_training(self):
        for training in [True,False]:
            env=VisualRace(ToyEnv(),training=training);env.reset()
            for _ in range(50):obs,r,t,tr,info=env.step(3)
            self.assertEqual(t,training)
            if training:self.assertEqual(info['training_end'],'stall')

    def test_training_collision_no_teleport_reward(self):
        base=ToyEnv();env=VisualRace(base,training=True);env.reset()
        base.info.update(progress=.25,collision_penalties=[35])
        _,r,t,_,_=env.step(3)
        self.assertTrue(t);self.assertLess(r,-2)


if __name__=='__main__':unittest.main()
