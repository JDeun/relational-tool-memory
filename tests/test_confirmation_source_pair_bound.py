import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_pair_bound as bound


class TestPairBound(unittest.TestCase):
    def test_ceiling(self):
        a = np.array([0, 0.25, 0.5, 0.9, 1])
        np.testing.assert_allclose(
            bound.ceiling(a, (0.4, 0.3, 0.25)), [0.3, 0.275, 0.25, 0.37, 0.4]
        )
        np.testing.assert_allclose(
            bound.ceiling(a, (0.4, 0.3, 0.1)), 0.2 * np.maximum(a, 1 - a)
        )
        with self.assertRaises(ValueError):
            bound.ceiling(a, (-1, 0.2, 0.1))

    def test_uninformative(self):
        j = np.full((2, 1, 2), 0.5)
        _s, r, p, i = bound.frontier(j, np.array([0.0, 0.2, 0.5, 1.0]))
        np.testing.assert_allclose(r, np.tile([0.1356, 0.25], (4, 1)))
        self.assertTrue(i[..., 0].all() and not i[..., 1].any())
        np.testing.assert_allclose(p, 0.5)

    def test_direct_counts(self):
        j = bound.populations(3)
        self.assertEqual(j.shape, (2, 180, 2))
        s, r, _p, _i = bound.frontier(j, np.array([0.0, 0.5, 1.0]))
        np.testing.assert_allclose(s[1, :, 0], s[1, :, 1], rtol=0, atol=1e-12)
        np.testing.assert_allclose(s[0, :, 0], s[2, :, 1], rtol=0, atol=1e-12)
        self.assertTrue((r[1] > r[0]).all())
        with self.assertRaises(ValueError):
            bound.frontier(j, np.array([-1.0]))
