"""Tests for the distinction between possible and observed replies."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_reply_fit as run


class Replies(unittest.TestCase):
    def test_same_pair_for_either_reply(self):
        x = np.random.default_rng(259301).random((8, 2, 8))
        a = x.copy()
        x[:, 1, 3] = 0
        a[:, 1, 3] = 1
        for v in (a, x):
            v[:, 1, 4] = v[:, 1, 3] - v[:, 1, 2]
        p = run.data.cases(x)
        np.testing.assert_array_equal(p, run.data.cases(a))
        np.testing.assert_array_equal(p[:, 0], x)
        np.testing.assert_array_equal(p[:, 1], a)
        a[0, 1, 4] = 0
        with self.assertRaises(AssertionError):
            run.data.cases(a)

    def test_weighted_mean(self):
        rng = np.random.default_rng(259302)
        v = rng.normal(size=(64, 2, 4))
        e = np.linspace(0, 1, len(v))
        a, m, _ = run.split(v, e, np.zeros_like(e))
        b, n, _ = run.split(v, e, np.ones_like(e))
        np.testing.assert_array_equal(m, n)
        np.testing.assert_allclose(
            (1 - e[:, None]) * a + e[:, None] * b, 0.0, atol=1e-14
        )
        np.testing.assert_allclose(m + a, v[:, 0], atol=1e-14)
        np.testing.assert_allclose(m + b, v[:, 1], atol=1e-14)
        np.testing.assert_array_equal(a[0], 0.0)
        np.testing.assert_array_equal(b[-1], 0.0)

    def test_switch_labels(self):
        rng = np.random.default_rng(259303)
        v = rng.random((32, 2, 4))
        e = rng.random(32)
        r = rng.integers(0, 2, 32)
        x = run.split(v, e, r)
        y = run.split(v[:, ::-1], 1 - e, 1 - r)
        for old, new in zip(x[:2], y[:2], strict=True):
            np.testing.assert_allclose(old, new, atol=1e-14, rtol=0)

    def test_insensitive(self):
        v = np.ones((8, 2, 4))
        e = np.linspace(0, 1, 8)
        x, _, _ = run.split(v, e, (e > 0.5).astype(int))
        np.testing.assert_array_equal(x, 0.0)
        with self.assertRaises(AssertionError):
            run.split(v, e, np.full(8, 0.5))


if __name__ == "__main__":
    unittest.main()
