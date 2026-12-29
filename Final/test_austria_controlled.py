import copy
import unittest
from test_racing import ToyEnv
from austria_controlled import CollisionCost, gate


class Tests(unittest.TestCase):
    def test_penalty_changes_collision_only(self):
        rewards = []
        for penalty in (2., 6.):
            base = ToyEnv()
            env = CollisionCost(base, penalty)
            env.reset()
            normal = env.step(3)[1]
            base.info.update(progress=.7, collision_penalties=[35])
            _, collision, done, _, _ = env.step(3)
            self.assertTrue(done)
            rewards.append((normal, collision))
        self.assertAlmostEqual(rewards[0][0], rewards[1][0])
        self.assertAlmostEqual(rewards[0][1]-rewards[1][1], 4.)

    def test_promotion_requires_fewer_collisions(self):
        baseline = {'grid': {'mean_score': 2., 'collisions': 3},
                    'random': {'net_progress': 1., 'collisions': 2, 'stalls': 0}}
        self.assertFalse(gate(baseline, baseline))
        candidate = copy.deepcopy(baseline)
        candidate['grid']['collisions'] = 2
        self.assertTrue(gate(candidate, baseline))
        candidate['grid']['mean_score'] = 1.8
        self.assertFalse(gate(candidate, baseline))


if __name__=='__main__':
    unittest.main()
