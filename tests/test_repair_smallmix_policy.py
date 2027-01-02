import unittest

import numpy as np
import rtm_repair_smallmix_policy as p


class Exact(unittest.TestCase):
    def test_measure(self):
        s = np.broadcast_to(
            np.arange(4)[None, :, None, None, None, None], (17, 4, 2, 2, 2, 16)
        )
        w = p.weights(s)
        for i in range(4):
            self.assertTrue((w[i] * 10 == p.DEN * (7 if i == 0 else 1)).all())

    def test_grid(self):
        x = p.grid(np.arange(4))
        self.assertTrue((x.sum(1) <= 16).all())
        self.assertTrue((np.gcd.reduce(x, axis=1) == 1).all())
        self.assertTrue(np.any((x == [2, 4, 1, 1]).all(1)))
        self.assertEqual(len(x), len(np.unique(x, axis=0)))
