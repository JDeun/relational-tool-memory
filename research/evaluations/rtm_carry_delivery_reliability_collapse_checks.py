"""Verify collapsed coefficients, independent least squares, and paired limits."""

import unittest

import numpy as np
import rtm_carry_delivery_reliability_collapse_trial as trial


class CollapseChecks(unittest.TestCase):
    def test_weighted_teacher(self):
        rng = np.random.default_rng(2030)
        x = rng.normal(size=(192, 2, 8))
        y = rng.normal(size=192)
        w = rng.integers(1, 4, size=192)
        c, rank, _ = trial.fit.distill(x, y, w)
        self.assertEqual(rank, 64)
        outer = np.stack([np.outer(a, b).ravel() for a, b in x])
        ref = np.linalg.lstsq(
            np.repeat(outer, w, axis=0), np.repeat(y, w), rcond=1e-10
        )[0]
        np.testing.assert_allclose(ref, c.ravel(), atol=1e-12, rtol=0)
        for j in (0, 1):
            z = x.copy()
            z[:, j] = 0
            np.testing.assert_array_equal(trial.fit.bilinear(z, c), np.zeros(len(z)))

    def test_merged_writes(self):
        rng = np.random.default_rng(2031)
        x = rng.normal(size=(16, 2, 8))
        u, v, h = rng.normal(size=(3, 8, 8))
        expected = np.array([(a @ u) @ h @ (b @ v) for a, b in x])
        np.testing.assert_allclose(
            trial.fit.bilinear(x, u @ h @ v.T), expected, atol=1e-12, rtol=0
        )

    def test_equivalence(self):
        draws = np.array([[0.0, 2.0], [1.0, 1.0], [2.0, 0.0]])
        d = np.full((2, 3), 1e-4)
        for a, ok in ((0.0, True), (4.9e-5, True), (5.1e-5, False), (-6e-5, False)):
            out = trial.row(np.full_like(d, a), d, d, draws)
            self.assertEqual(out["equivalent"], ok)
        with self.assertRaises(AssertionError):
            trial.row(d * 2.5, d, d, draws)
