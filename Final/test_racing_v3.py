import unittest
from test_racing import ToyEnv
from racing_v3 import MixedStart, acceptable, utility


class CaptureEnv(ToyEnv):
    def reset(self, **kwargs):
        self.options = kwargs.get('options')
        return super().reset(**kwargs)


class Tests(unittest.TestCase):
    def test_reset_modes_and_seed_reproducibility(self):
        base = CaptureEnv()
        for probability, expected in [(0., 'grid'), (1., 'random')]:
            env = MixedStart(base, probability, 7)
            env.reset()
            self.assertEqual(base.options['mode'], expected)
        env = MixedStart(base, .4, 7)
        def sequence():
            modes = []
            for i in range(20):
                env.reset(**({'seed': 73} if i==0 else {}))
                modes.append(base.options['mode'])
            return modes
        a, b = sequence(), sequence()
        self.assertEqual(a, b)
        self.assertEqual(set(a), {'grid', 'random'})

    def test_gate_rejects_score_collision_and_stall_regression(self):
        import copy
        baseline = {'grid': {'mean_score': 2., 'collisions': 1},
                    'random': {'net_progress': 1., 'collisions': 2, 'stalls': 0}}
        self.assertTrue(acceptable(baseline, baseline))
        for mode, key, value in [('grid','mean_score',1.8), ('grid','collisions',2),
                                 ('random','net_progress',.8), ('random','stalls',1)]:
            candidate = copy.deepcopy(baseline)
            candidate[mode][key] = value
            self.assertFalse(acceptable(candidate, baseline))
        candidate = copy.deepcopy(baseline)
        candidate['random']['collisions'] = 1
        self.assertGreater(utility(candidate), utility(baseline))


if __name__=='__main__':
    unittest.main()
