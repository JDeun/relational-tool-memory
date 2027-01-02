import unittest

import rtm_repair_memodaydory_stonepasslark as r
import torch


class Trace(unittest.TestCase):
    def test_project(self):
        p = torch.arange(40, dtype=torch.float64).reshape(1, 2, 10, 2) / 780
        for n in (30, 31, 40):
            z = r.project(p, n)
            self.assertGreaterEqual(float(z.min()), -1e-12)
            torch.testing.assert_close(z.sum((1, 3)), p.sum((1, 3)))

    def test_agree(self):
        seed = 301166001
        coef = r.m.fit(seed + 50000, 1)[1]
        weights, _ = r.learn(seed + 60000, coef, 1)
        z = r.run(seed, 3, "return", True, coef, r.damage(seed, 3, 3), weights)
        self.assertIn("shared_previous", z["scores"])
        self.assertEqual(z["scores"]["direct"], z["scores"]["memory"])
