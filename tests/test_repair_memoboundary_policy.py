import unittest

import numpy as np
import rtm_repair_memoboundary_policy as p


class TestSchedule(unittest.TestCase):
    def test_limits(self):
        for h in (0.0, 1.0):
            np.testing.assert_array_equal(np.flatnonzero(p.plan(h)), [0])
        np.testing.assert_array_equal(p.plan(0.5), True)
        with self.assertRaises(ValueError):
            p.plan(2)

    def test_symmetry(self):
        for h in (0.125, 0.25, 0.1):
            np.testing.assert_array_equal(p.plan(h), p.plan(1 - h))

    def test_observations(self):
        cnt, j = p.emitted()
        np.testing.assert_array_equal(cnt, 1)
        np.testing.assert_array_equal(j.sum(1), 1)
        np.testing.assert_array_equal(j.sum(2), 2)

    def test_renew(self):
        for h in (0.0, 0.05, 0.2, 0.8, 0.99):

            def score(v, h=h):
                a = np.arange(len(v))
                elapsed = a - np.maximum.accumulate(np.where(v, a, 0))
                return np.where(v, 0.0, abs(1 - 2 * h) ** elapsed).sum()

            optimum = max(
                score(np.array([1, *tail], bool)) for tail in np.ndindex(*([2] * 7))
            )
            self.assertAlmostEqual(optimum, score(p.plan(h, 8)))
