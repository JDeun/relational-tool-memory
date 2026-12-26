import unittest
from itertools import product

import numpy as np
import rtm_trust_ceiling as bound


class Bound(unittest.TestCase):
    def test_extrema(self):
        rng = np.random.default_rng(139701)
        for n in (1, 4, 8):
            p, c = rng.random(n), rng.random((3, n))
            y = np.array(list(product((0.0, 1.0), repeat=n)))[:, None, :]
            gains = ((c - y) ** 2 - (p - y) ** 2).mean(2)
            doc = bound.ceilings(p, c)
            np.testing.assert_allclose(gains.max(0), doc["single"], atol=1e-13)
            exact = (gains @ bound.WEIGHTS.T).max(0).min()
            self.assertAlmostEqual(exact, doc["bound"])
            self.assertLessEqual(gains.min(1).max(), doc["bound"] + 1e-12)

    def test_identical(self):
        p = np.array([0.0, 0.5, 1.0])
        c = np.stack([p, 1 - p, p])
        self.assertTrue(bound.ceilings(p, c)["excluded"])
        with self.assertRaises(AssertionError):
            bound.ceilings(p, c + 1)

    def test_joint(self):
        d = bound.ceilings([0.5], [[0.49], [0.51], [0.49]])
        self.assertGreater(min(d["single"]), bound.GATE)
        self.assertTrue(d["excluded"])
        self.assertAlmostEqual(d["bound"], 0.0001)
