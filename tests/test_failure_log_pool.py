"""R5818. Price two logs directly and test constraints on the population bounds."""

import unittest

import numpy as np
import rtm_failure_log_orientation as single
import rtm_failure_log_pool as pool
from test_failure_log_ceiling import HELD
from test_regex_alert_ceiling import _joint


def _two_logs():
    """At q=1/2, simultaneous bit reversal leaves only agreement informative."""
    h, multiplicity, _, _ = single.ceiling.population()
    joint = _joint(h, HELD) * multiplicity[:, None]
    # Group peer histories by P(past=0 | history), without quantization.
    peer, idx = np.unique(joint[:, 0] / joint.sum(axis=1), return_inverse=True)
    mass = np.bincount(idx, weights=joint.sum(axis=1))
    total = 0.0
    for start in range(0, len(peer), 64):
        block = slice(start, start + 64)
        # Shared polarity cancels. Two diagnostics agree with probability
        # .75² + .25² for equal past bits, or 2*.75*.25 for unequal bits.
        agreement_if_zero = 0.375 + 0.25 * peer[block, None]
        for likelihood in (agreement_if_zero, 1 - agreement_if_zero):
            e = joint[:, 0] * likelihood
            t = joint[:, 1] * (1 - likelihood)
            c = joint[:, 2] * (1 - likelihood)
            weight = e + t + c
            # Unnormalized posterior variances for both bits, with no paid
            # peer response available. Select one action after seeing both logs.
            skip = (e * (t + c) + c * (e + t)) / (2 * weight)
            past = 0.04 * weight + t * c / (2 * (t + c))
            current = 0.04 * weight + e * t / (2 * (e + t))
            best = np.minimum(skip, np.minimum(past, current))
            total += mass[block] @ best.sum(axis=1)
    return float(total)


class PooledLogs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid, cls.lo, cls.hi = pool.solve(32, 4)

    def test_unshared_and_two_log_value(self):
        np.testing.assert_allclose(self.grid, np.linspace(0, 1, 33), rtol=0, atol=1e-14)
        expected = np.array([single.risk(q, q) for q in self.grid])
        for bound in (self.lo, self.hi):
            self.assertEqual(bound.shape, (4, 33))
            self.assertTrue(np.isfinite(bound).all())
            np.testing.assert_allclose(bound[0], expected, rtol=0, atol=1e-12)
        exact = _two_logs()
        self.assertLessEqual(self.lo[1, 16], exact + 1e-12)
        self.assertGreaterEqual(self.hi[1, 16], exact - 1e-12)
        self.assertLess(exact, expected[16])
        self.assertGreater(exact, expected[0])

    def test_known_polarity_and_shape_constraints(self):
        lo, hi = self.lo, self.hi
        tol = 1e-12
        self.assertTrue((lo <= hi + tol).all())
        known = single.risk(1, 1)
        for bound in (lo, hi):
            np.testing.assert_allclose(bound[:, (0, -1)], known, atol=tol, rtol=0)
        # Check consistency with symmetry, nonincreasing risk in peer count
        # and concavity in q, without assuming either bound is itself concave.
        self.assertTrue((lo <= hi[:, ::-1] + tol).all())
        self.assertTrue((lo <= np.minimum.accumulate(hi, axis=0) + tol).all())
        for width in range(1, 17):
            chord = (lo[:, : -2 * width] + lo[:, 2 * width :]) / 2
            self.assertTrue((chord <= hi[:, width:-width] + tol).all())
