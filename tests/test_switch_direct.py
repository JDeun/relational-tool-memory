"""Synthetic reference checks for the direct payback controls."""

import unittest

import numpy as np
from switch_direct import fit, predict


class DirectTest(unittest.TestCase):
    def test_ties_and_cold_start(self):
        # Negative savings cannot pay back. At k=16, 64 bytes only breaks even.
        state = fit(np.zeros((4, 3)), [-3, 64, 64, 65])
        for mode in ("full", "history", "recent"):
            observed = predict(np.full((3, 3), -40), [1, 16, 17], state, mode)
            np.testing.assert_allclose(observed, [1 / 6, 2 / 6, 4 / 6])

    def test_duplicate_counts_and_rounding(self):
        state = fit([[0, 0, 0], [2, -1, 3], [-2, 1, -3], [8, 4, 12]], [1, 1, 0, 0])
        prior = 0.5
        for _ in range(3):
            prior = (2 + 8 * prior) / 11
        self.assertAlmostEqual(predict([[0, 0, 0]], [2048], state)[0], prior)

    def test_partial_fallback(self):
        state = fit([[0, 0, 0], [4, 0, 6], [4, 2, 6]], [-3, 4, 5])
        # Unseen tuple, with only the current 192-bin known.
        p = (2 + 8 * 3 / 5) / 10
        self.assertAlmostEqual(predict([[40, 10, 6]], [1024], state)[0], p)
        self.assertAlmostEqual(predict([[40, 0, 6]], [1024], state)[0], (1 + 8 * p) / 9)

    def test_inaccessible_columns(self):
        x = np.array([[4.0, 0.0, 0.0], [4.0, 2.0, 12.0], [8.0, 2.0, 0.0]])
        k = [50, 80, 90]
        for mode, omitted in (("recent", 0), ("history", 2)):
            state = fit(x, [-5, 88, 2])
            expected = predict(x, k, state, mode)
            changed = x.copy()
            changed[:, omitted] = [80, -80, 120]
            altered = fit(changed, [-5, 88, 2])
            changed[:, omitted] = np.nan
            np.testing.assert_array_equal(predict(changed, k, altered, mode), expected)

    def test_against_explicit_counts(self):
        rng = np.random.default_rng(490901001)
        x = rng.integers(-10, 12, size=(150, 3))
        y = rng.integers(-6, 65, size=len(x))
        q = rng.integers(-14, 14, size=(40, 3))
        k = rng.integers(1, 120, size=len(q))
        state = fit(x, y)
        for mode, path in (
            ("history", [[1], [0, 1]]),
            ("recent", [[2], [1, 2]]),
            ("full", [[2], [1, 2], [0, 1, 2]]),
        ):
            refs = []
            for query, count in zip(q, k, strict=True):
                win = count * y > 1024
                p = (1 + win.sum()) / (2 + len(y))
                match = np.round(x / [4, 2, 6]) == np.round(query / [4, 2, 6])
                for cols in path:
                    mask = match[:, cols].all(axis=1)
                    p = (win[mask].sum() + 8 * p) / (mask.sum() + 8)
                refs.append(p)
            np.testing.assert_allclose(predict(q, k, state, mode), refs, rtol=1e-14)

    def test_bad_shapes_and_budgets(self):
        with self.assertRaises(ValueError):
            fit(np.zeros((0, 3)), [])
        state = fit([[1, 2, 3]], [2])
        for bad in ([-1], [0], [1.5], [1, 2], [np.nan]):
            with self.assertRaises(ValueError):
                predict([[1, 2, 3]], bad, state)
