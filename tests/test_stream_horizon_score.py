import unittest

import numpy as np
import rtm_carry_online_budget_stream_horizon_score as m


class Check(unittest.TestCase):
    def test_agrees_with_weighting_after_replies(self):
        rng = np.random.default_rng(91)
        g = rng.normal(size=(3, 12, 9))
        w = rng.uniform(size=(5, 9))
        p = rng.dirichlet(np.ones(3), 9).T
        got = (p[:, None] * m.cross(g, w)).sum(0)
        self.assertEqual(got.shape, (60, 9))
        for j in range(5):
            np.testing.assert_allclose(
                got[j * 12 : (j + 1) * 12], (p[:, None] * g).sum(0) * w[j], atol=1e-14
            )

    def test_rejects_shape(self):
        with self.assertRaises(ValueError):
            m.cross(np.ones((3, 12, 9)), np.ones((5, 1)))

    def test_rejects_route_swap(self):
        old = np.zeros((2, len(m.src.NAMES)))
        old[:, 0] = 1
        x = np.zeros((2, 60))
        with self.assertRaises(AssertionError):
            m.audit(x, old)
        x[:, 12] = 1
        y, e = m.audit(x, old)
        self.assertEqual(e, 0)
        self.assertEqual(y.shape, (2, 61))
