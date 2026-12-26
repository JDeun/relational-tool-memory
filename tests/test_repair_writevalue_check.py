"""Synthetic controls for R7236."""

import unittest

import numpy as np
from rtm_repair_writevalue_check import rebuild, refit


class WriteValue(unittest.TestCase):
    def test_weighted_fit_and_choices(self):
        rng = np.random.default_rng(7236)
        d, a = rng.uniform(-1, 1, (2, 3, 5, 7))
        C = rng.random(d.shape)
        y = rng.normal(size=(*d.shape, 2))
        w = rng.random(d.shape)
        w[0, 0] = 0
        w /= w.sum()
        beta = refit(d, a, C, y, w)
        mode = rebuild(d, a, C, beta)
        self.assertEqual(mode.shape, (3, *d.shape))
        self.assertEqual(mode.dtype, np.int8)
        design = []
        for r, s, p in zip(d.flat, a.flat, C.flat, strict=True):
            e = s * (1 - abs(r))
            row = [1, abs(r), abs(s), abs(e), abs(r + e), r * s]
            design.append(row + [v * (2 * p - 1) for v in row])
        for i, active in enumerate((range(12), [0, 6], range(6))):
            x = np.array(design)[:, active]
            xtw = x.T * w.ravel()
            penalty = np.diag([0] + [0.01] * (len(active) - 1))
            b = np.linalg.solve(xtw @ x + penalty, xtw @ y.reshape(-1, 2))
            np.testing.assert_allclose(beta[i, active], b, atol=1e-12, rtol=0)
            np.testing.assert_array_equal(np.delete(beta[i], active, axis=0), 0)
            scores = np.column_stack((np.zeros(d.size), x @ b))
            np.testing.assert_array_equal(mode[i].ravel(), scores.argmax(1))

    def test_intercept_and_tie_priority(self):
        beta = refit(0.3, -0.7, 0.25, [0.6, -0.8], 1)
        np.testing.assert_allclose(beta[:, 0], np.tile([0.6, -0.8], (3, 1)), atol=1e-14)
        np.testing.assert_allclose(beta[:, 1:], 0, atol=1e-14)
        beta.fill(0)
        beta[:, 0] = [[0, -1e-12], [-0.6e-12, -1.2e-12], [-2e-12, -3e-12]]
        np.testing.assert_array_equal(rebuild(0, 0, 0.5, beta), [2, 1, 0])

    def test_bad_inputs(self):
        for w in ([-0.1, 1.1], [0.1, 0.8], [np.nan, 1]):
            with self.assertRaises(ValueError):
                refit([1, 0], [0, 1], [0, 1], np.ones((2, 2)), w)
        with self.assertRaises(ValueError):
            rebuild([0, 1], 0, [0, 1], np.zeros((3, 12, 2)))
        with self.assertRaises(ValueError):
            rebuild(1, 0, 0, np.full((3, 12, 2), np.inf))
