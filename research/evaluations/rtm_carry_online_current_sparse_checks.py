"""Check the eight-read cap, invalidation, future isolation and prefix audit."""

import unittest

import numpy as np
import rtm_carry_online_current_sparse as sparse


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.checks = np.zeros((1, 2, 64), bool)
        self.checks[..., [3, 5, 13, 19, 22, 32, 47, 55]] = True
        self.d = np.full((1, 2, 64), 0.6)

    def test_invalidate(self):
        x, r = sparse.select(self.d, self.checks, 0.5, "trigger")
        keep, r2 = sparse.select(self.d, self.checks, 0.5, "retain")
        np.testing.assert_array_equal(r, r2)
        np.testing.assert_array_equal(r.sum(-1), 8)
        np.testing.assert_array_equal(x[0, 0, :9], [-1, -1, -1, 3, 3, -1, -1, -1, 8])
        np.testing.assert_array_equal(keep[0, 0, 5:8], 3)
        scores = np.broadcast_to(np.arange(64) + 1, (3, 1, 2, 64))
        clean = sparse.gather(scores, x)
        used = sparse.gather(np.where(r, scores, np.nan), x)
        np.testing.assert_array_equal(used, clean)
        np.testing.assert_array_equal(clean[..., 5], 0.0)

    def test_no_peek(self):
        for policy in sparse.POLICIES:
            idx, _ = sparse.select(self.d, self.checks, 0.8, policy)
            for t in (0, 1, 3, 8, 27, 62):
                d = self.d.copy()
                d[..., t:] = 1.0
                c = self.checks.copy()
                c[..., t:] = False
                other, _ = sparse.select(d, c, 0.8, policy)
                np.testing.assert_array_equal(other[..., :t], idx[..., :t])

    def test_prefix(self):
        t = np.arange(6, 62, 7)[None, :]
        flips = np.arange(9)[None, :]
        x = np.zeros((1, 9, 64))
        x[0, 1, 6] = 1
        x[0, 3, 6] = 1
        x[0, 5, 6] = 1
        x[0, 7, 6] = 1
        self.assertEqual(sparse.prefix.audit(x, t, flips)[1], 0)
        x[0, 1, 5] = 1
        self.assertEqual(sparse.prefix.audit(x, t, flips)[1], 1)
