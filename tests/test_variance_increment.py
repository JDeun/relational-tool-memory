"""Independent small tests for the R5265 supplementary analysis."""

import importlib.util
import unittest
from unittest.mock import patch

READY = all(
    importlib.util.find_spec(k) is not None
    for k in ("numpy", "torch", "rtm_carry_online_budget_variance_increment")
)
if READY:
    import numpy as np
    import rtm_carry_online_budget_variance_increment as inc


@unittest.skipUnless(READY, "Requires the RTM evaluation environment")
class TestVarianceIncrement(unittest.TestCase):
    def test_chronology_includes_tie_and_late(self):
        steps = np.array([[0, 1, 2, 3, 4, 5, 7, 9], [0, 1, 2, 3, 4, 5, 11, 14]])
        middle, late = inc.phases(steps)
        self.assertFalse(middle[0, 0, :9].any())
        self.assertTrue(middle[0, 0, 9:].all())
        self.assertFalse(late[0].any())
        self.assertFalse(middle[1].any())
        self.assertFalse(late[1, 0, :11].any())
        self.assertTrue(late[1, 0, 11:].all())

    def test_direct_brier_vs_coefficients(self):
        rng = np.random.default_rng(5265)
        mean = rng.random((3, 4, 2, 5))
        live, direct, dmean, odds = rng.random((4, *mean.shape))
        y = rng.integers(0, 2, size=(4, 1, 5))
        early = np.array([False, True, True, False, False])
        late = np.array([False, False, False, True, True])
        live[..., 0] = mean[..., 0]
        result, err = inc.terms(y, (live, mean, direct, dmean, odds), early, late)
        self.assertLess(err, 1e-12)
        for t, u in ((1.0, 0.0), (0.37, 0.86), (0.0, 1.0), (0.0, 0.0)):
            predicted = mean + (live - mean) * (t * early + u * late)
            expected = ((mean - y) ** 2 - (predicted - y) ** 2).mean(-1)
            got = (
                t * result[:, 0]
                - t * t * result[:, 1]
                + u * result[:, 2]
                - u * u * result[:, 3]
            )
            np.testing.assert_allclose(got, expected, atol=1e-15, rtol=0.0)
        val = (
            (mean - y) ** 2 - (live - y) ** 2 + (direct - y) ** 2 - (dmean - y) ** 2
        ).mean(-1)
        np.testing.assert_allclose(result[:, 6], val, atol=1e-15, rtol=0.0)
        live[..., 0] += 0.01
        with self.assertRaises(AssertionError):
            inc.terms(y, (live, mean, direct, dmean, odds), early, late)

    def test_joint_bootstrap_uses_paired_schedules(self):
        x = np.random.default_rng(125).normal(size=(4, 2, 128, 2, 3, 10))
        x[:, :, :, 1] = -x[:, :, :, 0]
        with patch.object(inc, "DRAWS", 64):
            point, se, valid, q = inc.bands(x)
        self.assertTrue(np.isfinite(q))
        self.assertTrue(valid[:4].all())
        self.assertFalse(valid[4].any())
        np.testing.assert_array_equal(se[4], 0)
        np.testing.assert_array_equal(point[4], 0)

    def test_upper_bound_and_zero_variance(self):
        mu = np.array([1.0, 2.0, -1.0, 0.0, -2.0, 0.0, -2.0, -3.0, -5.0, 0.1])
        se = np.ones_like(mu) * 0.1
        valid = np.ones(len(mu), dtype=bool)
        result = inc.describe(mu, se, valid, 2.0)
        self.assertEqual(result["oracleFractions"], [0.25, 0.0])
        self.assertAlmostEqual(result["oracleVsOdds"], -2.875)
        self.assertGreater(result["upperVsOdds"], result["oracleVsOdds"])
        self.assertLess(result["upperVsOdds"], 0.0)
        valid[1] = False
        self.assertIsNone(inc.describe(mu, se, valid, 2.0)["upperVsOdds"])
