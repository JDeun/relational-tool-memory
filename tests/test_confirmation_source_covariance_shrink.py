import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_covariance_shrink as s


class TestConditionalTrust(unittest.TestCase):
    def test_unavailable_feedback_and_history(self):
        n = 60
        ids = np.arange(n)
        start = ids * 5
        duration = 1 + ids % 20
        hist = s.metrics.cv.history(
            {"ids": ids, "start": start, "duration": duration, "pr": ids % 2 == 0}
        )
        num = np.full((n, 2, 3, 8), 0.03)
        den = np.full_like(num, 0.1)
        alpha = s.shrink(num, den, hist)
        s.audit(alpha, num, den, start, duration, ids)
        self.assertTrue((alpha[:8] == 0).all())
        self.assertTrue((alpha[-1] > 0).all())
        for i in range(n):
            bad = num.copy()
            bad[start + duration >= start[i]] = -1
            np.testing.assert_array_equal(alpha[i], s.shrink(bad, den, hist)[i])
        hist[-1, 0] = n - 1
        with self.assertRaises(ValueError):
            s.shrink(num, den, hist)

    def test_direction_and_overshoot(self):
        n = 40
        p = np.broadcast_to(
            np.array([0.01, 0.79, 0.2]), (n, 2, 3, len(s.metrics.ARMS), 3)
        ).copy()
        p[..., 0, :] = [0.01, 0.29, 0.7]
        ids = np.arange(n)
        start = ids * 1000
        duration = ids + 1
        y = np.where(ids % 5 < 2, 2, 1)
        hist = s.metrics.cv.history(
            {"ids": ids, "start": start, "duration": duration, "pr": ids % 2 == 0}
        )
        doc, d = s.evaluate(p, y, start, duration, ids, hist)
        for key, want in (
            ("G", 0.2),
            ("V", 0.25),
            ("fullGain", -0.05),
            ("bestConstant", 0.4),
            ("optimisticGain", 0.04),
        ):
            np.testing.assert_allclose(d[key][..., 0], want, rtol=0, atol=1e-13)
        self.assertFalse(doc["passed"])
        np.testing.assert_array_equal(d["optimisticGain"][..., 1:], 0)

    def test_common_check_reveals_early_only(self):
        p = np.broadcast_to(
            np.array([0.5, 0.2, 0.3]), (3, 2, 3, len(s.metrics.ARMS), 3)
        ).copy()
        a, b, ask = s.project(p, np.arange(3))
        self.assertTrue(ask.all())
        np.testing.assert_allclose(a[0], 0.0)
        np.testing.assert_allclose(b[1:], 0.6)
