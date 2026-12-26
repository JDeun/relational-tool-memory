"""Timing, scope and empty support for restoration oracles."""

import unittest

import numpy as np
import rtm_carry_online_timing as timing


class TimingTests(unittest.TestCase):
    def test_between_and_after(self):
        steps = np.arange(2, 34, 4)[None, :]
        t = np.arange(64)
        state = t[None, :] >= 5
        p = np.full((1, 1, 64), 0.5)
        m = np.zeros((*p.shape, 8))
        m[..., 0] = 0.2
        m[..., 1] = 0.2 * (t >= 5)
        mass = m.sum(-1) + 0.05 * (t > 30)
        (a, b, c, d), lag, back = timing.compare(m, m, p, steps, mass, mass, state)
        np.testing.assert_array_equal(np.flatnonzero(lag), [5])
        self.assertLess(a[0, 0, 5], 0.5)
        self.assertGreater(b[0, 0, 5], 0.5)
        self.assertGreater(c[0, 0, 5], b[0, 0, 5])
        self.assertGreater(c[0, 0, 31], b[0, 0, 31])
        self.assertFalse(back.any())
        np.testing.assert_array_equal(d[..., 5:], 1.0)

    def test_no_possible_restore(self):
        steps = np.arange(8)[None, :]
        p = np.full((1, 2, 64), 0.7)
        m = np.zeros((*p.shape, 8))
        state = np.arange(64)[None, :] >= 9
        q, lag, back = timing.compare(m, m, p, steps, m.sum(-1), m.sum(-1), state)
        np.testing.assert_array_equal(q, np.broadcast_to(p, q.shape))
        np.testing.assert_array_equal(lag, state)
        np.testing.assert_array_equal(back, np.broadcast_to(state, p.shape))
