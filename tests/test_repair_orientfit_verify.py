import unittest

import numpy as np
import rtm_repair_orientfit_verify as v


class Check(unittest.TestCase):
    def test_all_groups(self):
        rng = np.random.default_rng(7128)
        a = rng.integers(-1, 2, (8, 190, 4))
        b = rng.integers(-1, 2, (8, 190, 36, 6))
        c = rng.random((8, 190, 2))
        d = v.score.performance(a, b, c)
        d.update(orient=a, ticket=b, prob=c)
        self.assertLess(v.recount(d).max(), 1e-12)
        d["response"][0, 0] += 0.01
        with self.assertRaises(ValueError):
            v.recount(d)
