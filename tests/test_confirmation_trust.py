import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_trust as t


class TestTrust(unittest.TestCase):
    def test_timing(self):
        d = {
            "first": np.full(4, 0.25),
            "lag": np.arange(4),
            "index": np.array([[0] * 4, [0] * 4, np.arange(4)]),
            "log": np.ones(4),
        }
        schedule = np.array([[0, 1, 2, 3, 4, -2, 2]])
        ids = np.array([0, 1]).reshape(2, 1, 1, 1)
        gate = np.array([0.25, 0.75]).reshape(ids.shape)
        s = np.arange(12, dtype=float).reshape(3, 2, 2)
        q = np.full((3, 4), 0.5)
        x = t.features(d, t.current(ids, gate, schedule, 0, d), s, q)
        gate[1] = 0
        s[:, 1] *= -1
        y = t.features(d, t.current(ids, gate, schedule, 0, d), s, q)
        np.testing.assert_array_equal(x[:, :2], y[:, :2])
        np.testing.assert_array_equal(x[:, :2, 12:], 0.0)
        self.assertFalse(np.array_equal(x, y))
        np.testing.assert_array_equal(t.previous(d), [1, 2, 3])

    def test_no_other_paths(self):
        d = {"index": np.array([[0, 1], [0, 0], [1, 2]]), "lag": np.array([0, 1])}
        with self.assertRaises(ValueError):
            t.previous(d)

    def test_control(self):
        x = np.arange(84.0).reshape(3, 2, 14)
        w = np.ones(14)
        off = x.copy()
        off[..., 10:] = 0
        np.testing.assert_array_equal(t.rates(x, w, 6), t.rates(off, w))
        np.testing.assert_array_equal(
            t.rates(x, w, 7) + t.rates(x, w, 8) + t.rates(x, w),
            3 * t.rates(x, w, 6) + x[..., 10:].sum((0, 2)),
        )

    def test_unseen(self):
        stats = np.zeros((4, 6, 14, 15))
        stats[0] = np.nan
        np.testing.assert_array_equal(t.fit(stats, 0), 0.0)
        with self.assertRaises(ValueError):
            t.fit(stats, 2)
