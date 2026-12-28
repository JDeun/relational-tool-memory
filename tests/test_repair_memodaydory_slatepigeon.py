import unittest

import numpy as np
import rtm_repair_memodaydory_slatepigeon as a


class Trust(unittest.TestCase):
    def test_past(self):
        rng = np.random.default_rng(115599001)
        p = rng.dirichlet(np.ones(35))
        state = a.g.reset(p, 35), 0.5
        l = rng.uniform(0.002, 0.15, (16, 35))
        par = {"eps": 0.16, "pair": (0.8, 0.4)}
        x, y, s = a.forecast(state, l, par)
        l[8:] = 0.01
        v, _, q = a.forecast(state, l, par)
        np.testing.assert_array_equal(x[:9], v[:9])
        self.assertTrue(0.05 < s[1] < 0.95 and s[1] != q[1])
        np.testing.assert_allclose(x.sum(1), 1)
        np.testing.assert_allclose(x[0], y[0] * 0.5 + np.eye(35)[22] * 0.5)
        np.testing.assert_allclose(a.g.ref.DISTR[22], np.full(16, 1 / 16))
        np.testing.assert_allclose(
            a.g.P[22] @ a.g.f.kernel(0.75)[15].T, np.full(16, 1 / 16)
        )
