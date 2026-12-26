import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_stop_outcome as s


class TestLocalOutcome(unittest.TestCase):
    def test_weight(self):
        x = np.array([0.0, 1.0, 1.0, 1.0])[:, None, None]
        p = s.level(x, np.array([0, 1, 4]))
        self.assertEqual(float(p.mean()), 0.5)
        with self.assertRaises(ValueError):
            s.level(x, np.array([0, 2, 2, 4]))

    def test_gate(self):
        x = np.full((2, 3, 20), 0.01)
        np.testing.assert_array_equal(s.gates(x), True)
        for arm, gate in (("fixed8", 0), ("recent", 1), ("teacher", 2), ("vote", 3)):
            y = x.copy()
            y[1, 0, s.ARMS.index(arm) - 1] = -0.01
            self.assertFalse(s.gates(y)[1, 0, gate])
            self.assertTrue(s.gates(y)[0, 0, gate])

    def test_strict_band(self):
        x = np.full((2, 3, 20), 0.001)
        x[..., s.ARMS.index("fixed7") - 1] = 0.0001
        x[..., s.ARMS.index("teacher") - 1] = -0.001
        np.testing.assert_array_equal(s.gates(x)[..., :3], True)
        np.testing.assert_array_equal(s.gates(x, strict=True), False)

    def test_truth_attribution(self):
        n = int(s.OFFSET[-1])
        y = np.arange(n) % 2
        p = y[:, None, None, None].astype(float)
        v = {
            "before": p,
            "after": p,
            "inspect": np.ones_like(p, dtype=bool),
            "depth": np.ones((640, 1, 1, 1), np.int8),
            "reports": np.zeros((n, 2), np.int8),
        }
        value = s.metrics(v, y)
        np.testing.assert_allclose(
            value[:, 0, 0, 0, 5], 0.03 + 0.015 / np.diff(s.OFFSET)
        )
        np.testing.assert_allclose(value[..., 0], 0)
