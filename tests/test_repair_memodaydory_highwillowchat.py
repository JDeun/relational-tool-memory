import unittest

import numpy as np
import rtm_repair_memodaydory_highwillowchat as r
import torch


class Transport(unittest.TestCase):
    def test_move(self):
        p = np.arange(1.0, 41.0).reshape(2, 10, 2)
        p /= p.sum()
        w = [np.zeros(z) for z in r.SHAPES]
        w[-1] = r.BASE
        ref = p.sum()
        np.testing.assert_allclose(
            r.move(torch.from_numpy(p), torch.from_numpy(r.BASE)).numpy().sum(),
            ref,
            rtol=0,
            atol=1e-12,
        )

    def test_live(self):
        seed = 295166001
        coef = r.m.fit(seed + 50000, 1)[1]
        models, stats = r.learn(seed + 60000, coef, 1)
        self.assertEqual(len(stats["grid"]["memory"]), 6)
        v = r.run(seed, 3, "return", True, coef, True, models)
        self.assertEqual(v["scores"]["memory"], v["scores"]["direct"])
        self.assertLess(v["error"], 1e-10)
