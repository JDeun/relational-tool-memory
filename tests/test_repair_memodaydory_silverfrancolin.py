import unittest

import numpy as np
import rtm_repair_memodaydory_silverfrancolin as s


class Rates(unittest.TestCase):
    def test_closed(self):
        rng = np.random.default_rng(103399001)
        p, q = rng.dirichlet(np.ones(22), 2)
        a = rng.uniform(0.01, 0.11, (16, 22))
        rows, last = s.scan(p, q, a, s.FIX)
        u = 0.75 * p + 0.25 * (0.5 * q + 0.5 / 22)
        for w, y in zip(rows, a, strict=True):
            np.testing.assert_allclose(w, u)
            u = u * y / (u @ y)
        np.testing.assert_allclose(last, u)

    def test_paths(self):
        p = s.trainpaths(np.random.default_rng(103399002))
        self.assertFalse(set(p) & set(s.gen.PATHS))
        self.assertIn(s.trial(103399003)["pair"], s.GRID)
