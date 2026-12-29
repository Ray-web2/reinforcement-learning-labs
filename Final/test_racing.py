import unittest
from unittest.mock import patch
import numpy as np
import gymnasium as gym
from racing import TrainingReward, connect, score


class ToyEnv(gym.Env):
    observation_space = gym.spaces.Box(0, 255, (3, 128, 128), np.uint8)
    action_space = gym.spaces.Box(-1, 1, (2,), np.float32)

    def reset(self, **kwargs):
        self.info = dict(lap=1, progress=0.2, collision_penalties=[])
        return np.zeros((3, 128, 128), np.uint8), self.info.copy()

    def step(self, action):
        return np.zeros((3, 128, 128), np.uint8), 123, False, False, self.info.copy()


class Tests(unittest.TestCase):
    def test_reward_direction_and_recovery(self):
        base = ToyEnv()
        env = TrainingReward(base)
        env.reset()
        base.info['progress'] = 0.21
        self.assertGreater(env.step(np.zeros(2))[1], 0)
        base.info['progress'] = 0.20
        self.assertLess(env.step(np.zeros(2))[1], 0)
        base.info.update(progress=0.25, collision_penalties=[35])
        self.assertLess(env.step(np.zeros(2))[1], -1)

    def test_lap_score(self):
        self.assertAlmostEqual(score(dict(lap=2, progress=0.25)), 1.25)

    def test_client_terminal_on_get(self):
        with patch('requests.Session') as cls:
            session = cls.return_value.__enter__.return_value
            session.get.return_value.json.return_value = {'terminal': True}
            connect(None, 'http://localhost')
            session.post.assert_not_called()

    def test_client_action_and_terminal(self):
        class Agent:
            def predict(self, obs, deterministic):
                assert obs.shape == (3, 128, 128)
                return np.array([2., -2.]), None
        with patch('requests.Session') as cls:
            session = cls.return_value.__enter__.return_value
            session.get.return_value.json.return_value = {'observation': np.zeros((3,128,128)).tolist()}
            session.post.return_value.json.return_value = {'terminal': True}
            connect(Agent(), 'http://localhost')
            self.assertEqual(session.post.call_args.kwargs['json']['action'], [1., -1.])


if __name__ == '__main__':
    unittest.main()
