import unittest

import numpy as np
import rtm_repair_memodaydory_ringhawk as r


class Target(unittest.TestCase):
    def test_equal(self):
        d = {
            "ans": np.ones((1, 2)),
            "prob": np.full((1, 2, 4), 0.25),
            "evidence": np.zeros((1, 6, 2), int),
        }
        _q, c, v = r.routes(d, "answer")
        self.assertEqual(int(c.sum()), 0)
        np.testing.assert_allclose(v, [0.25])
        _, _, a = r.routes(d, "address")
        np.testing.assert_allclose(a, [float(r.m.plan(r.m.prior(1), 6)[0] / 16)])

    def test_posterior(self):
        np.testing.assert_allclose(r.belief(1, 0, 1), [[0.25, 0.75], [0.3125, 0.6875]])
