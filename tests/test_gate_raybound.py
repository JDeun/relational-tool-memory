"""Check continuous bounds at endpoints, a smooth maximum and a crossing."""

import importlib.util
import unittest

READY = all(
    importlib.util.find_spec(k) is not None
    for k in ("numpy", "rtm_carry_online_budget_gate_raybound")
)
if READY:
    import numpy as np
    from rtm_carry_online_budget_gate_raybound import bound


@unittest.skipUnless(READY, "Requires NumPy and RTM evaluation path")
class TestRayBound(unittest.TestCase):
    def test_certificate(self):
        for start, linear, bend, maximum in (
            ([0.0], [1.0], [1.0], 0.25),
            ([-1.0], [-0.5], [1.0], -1.0),
            ([0.0], [1.0], [0.0], 1.0),
            ([0.0, 1.0], [1.0, -2.0], [0.0, 0.0], 1.0 / 3),
            ([0.0], [0.0], [0.0], 0.0),
        ):
            r = bound(*map(np.asarray, (start, linear, bend)))
            self.assertLessEqual(r["lower"], maximum + 1e-15)
            self.assertGreaterEqual(r["upper"], maximum)
            self.assertLess(r["upper"] - r["lower"], 1e-12)
            for i, slope, intercept in r["planes"]:
                t = np.linspace(0.0, 1.0, 129)
                self.assertTrue(
                    (
                        slope * t + intercept + 1e-15
                        >= start[i] + linear[i] * t - bend[i] * t * t
                    ).all()
                )

    def test_reject_convex_loss_gain(self):
        with self.assertRaises(AssertionError):
            bound(np.zeros(1), np.ones(1), -np.ones(1))
