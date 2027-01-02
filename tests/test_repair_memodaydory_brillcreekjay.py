import unittest

import numpy as np
import rtm_repair_memodaydory_brillcreekjay as r
import torch


class Transport(unittest.TestCase):
    def test_move(self):
        p = np.arange(1.0, 41.0).reshape(2, 10, 2)
        p /= p.sum()
        w = [np.zeros(z) for z in r.SHAPES]
        w[-1] = r.BASE
        _, ref = r.independent(np.zeros(16), np.zeros(42), np.zeros(10), w, p)
        np.testing.assert_allclose(
            r.move(torch.from_numpy(p), torch.from_numpy(r.BASE)).numpy(),
            ref,
            rtol=0,
            atol=1e-12,
        )

    def test_live(self):
        seed = 294966001
        coef = r.m.fit(seed + 50000, 1)[1]
        models, _ = r.learn(seed + 60000, coef, 1)
        v = r.run(seed, 3, "return", True, coef, True, models)
        self.assertEqual(v["scores"]["memory"], v["scores"]["direct"])
        self.assertLess(v["error"], 1e-10)
