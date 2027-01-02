import unittest

import rtm_repair_memodaydory_oatfinch as t
import torch


class Expected(unittest.TestCase):
    def test_log(self):
        v = t.loss(
            torch.ones(3, 1),
            torch.ones(3, 1, 6, 2, 4),
            torch.zeros(3, 6, dtype=torch.long),
            torch.arange(3),
        )
        self.assertAlmostEqual(float(v), float(1.5 * t.np.log(2)), places=6)

    def test_train(self):
        torch.set_num_threads(1)
        rng = t.np.random.default_rng(9224105)
        sys, _ = t.fit(9224106, rng, 8, 2)
        arms = t.evaluate(sys, [t.k.sample(rng, env, True) for env in t.s.TEST])
        for name in ("early_local", "middle_query", "middle_off"):
            self.assertTrue(t.np.isfinite(arms[name]).all())
