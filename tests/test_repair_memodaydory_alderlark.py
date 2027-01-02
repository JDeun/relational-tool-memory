import unittest

import numpy as np
import rtm_repair_memodaydory_alderlark as r


class Change(unittest.TestCase):
    def test_prior(self):
        self.assertAlmostEqual(r.FAMILY.sum(), 1.0)
        state = (
            np.random.default_rng(108799001).dirichlet(np.ones(35**2)).reshape(35, 35)
        )
        for w in (r.UNIFORM, r.FAMILY):
            for pair in r.GRID:
                self.assertLess(r.check(state, pair, w), 1.0e-12)

    def test_order(self):
        rng = np.random.default_rng(108799002)
        state = r.reset(rng.random(35), 35)
        obs = rng.random((16, 35))
        p = r.scan(state, obs, (0.8, 0.5))[0]
        obs[6:, :10] *= 0.1
        q = r.scan(state, obs, (0.8, 0.5))[0]
        np.testing.assert_array_equal(p[:7], q[:7])
        self.assertGreater(abs(p[7:] - q[7:]).max(), 0)
