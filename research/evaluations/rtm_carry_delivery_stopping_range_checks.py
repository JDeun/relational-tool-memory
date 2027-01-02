"""Exhaustive two-check comparison including open endpoints for finite corrections."""

import itertools
import unittest

import numpy as np
import rtm_carry_delivery_stopping_range as study


class BoundedTimingTests(unittest.TestCase):
    def test_endpoints(self):
        b = np.array([-2.0, 2.0, 0.0, -0.5, 0.5])
        s = np.array([1.0, -1.0, 0.0, 1.0, -1.0])
        take, wait = study.masks(b, s)
        np.testing.assert_array_equal(take[3], [False, True, True, True, True])
        np.testing.assert_array_equal(wait[3], [True, False, True, True, True])
        self.assertTrue(take[0, 2] and not wait[0, 2])
        self.assertFalse(wait[8, 2])
        self.assertFalse(take[1, 3] or wait[1, 4])

    def test_two_checks(self):
        g = np.array([[1.0, 0.0, -1.0, 2.0], [0.0, 1.0, 1.0, -1.0]])
        q = np.array([0.1, 0.3, 0.4, 0.2])
        for b in itertools.product([-0.4, 0.3, -2.0, 2.0], repeat=2):
            b = np.array(b)
            s = np.array([0.4, -0.2])
            result = study.optimize(g, q, b, s)
            for j, r in enumerate(study.RADII):
                moves = [[-r * 0.999, 0, r * 0.999] for _ in b]
                opts = []
                for delta in itertools.product(*moves):
                    stop = b + delta >= 0
                    opts.append(
                        sum(q[i] * g[int(not stop[i % 2]), i] for i in range(4))
                    )
                self.assertAlmostEqual(max(opts), result[j])
