"""Cross-fitting excludes the scored block and projects a disabled write to zero."""

import unittest

import numpy as np
import rtm_record_residual as study


class Residual(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1140)
        self.x = rng.normal(size=(2, 7, 16, 3))
        self.s = rng.normal(size=self.x.shape[:-1])

    def test_crossfit(self):
        a, c, stats = study.project(self.x, self.s)
        s = self.s.copy()
        s[0] += 20
        changed, _, other = study.project(self.x, s)
        np.testing.assert_array_equal(a[0], changed[0])
        self.assertEqual(stats[0]["weights"], other[0]["weights"])
        self.assertGreater(abs(a[1] - changed[1]).max(), 1.0)
        np.testing.assert_allclose(a + c, self.s, atol=1e-12)

    def test_exact_and_rank(self):
        x = self.x.copy()
        x[..., 1] = x[..., 0]
        s = x @ np.array([0.3, 0.2, 0.7])
        a, c, stats = study.project(x, s)
        np.testing.assert_allclose(a, s, atol=1e-12)
        np.testing.assert_allclose(c, 0.0, atol=1e-12)
        for row in stats:
            self.assertEqual(row["rank"], 2)
            self.assertAlmostEqual(row["explained"], 1.0)

    def test_disabled_and_tie(self):
        a, c, _ = study.project(self.x, np.zeros_like(self.s))
        np.testing.assert_array_equal(a, 0)
        np.testing.assert_array_equal(c, 0)
        self.x[:, 2] = 0
        self.s[:, 2] = 0
        a, c, _ = study.project(self.x, self.s)
        np.testing.assert_array_equal(a[:, 2], 0)
        np.testing.assert_array_equal(c[:, 2], 0)
