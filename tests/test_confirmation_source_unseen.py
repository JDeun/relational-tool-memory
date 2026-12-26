import unittest
from itertools import combinations, product

import numpy as np
import rtm_carry_online_budget_confirmation_source_stream as stream
import rtm_carry_online_budget_confirmation_source_unseen as m


def brute(q):
    """Enumerate 1,129 distinct paths without using the grouped likelihood."""
    pmfs = []
    for k in range(17):
        p = np.ones(1)
        for r in [q[1]] * k + [q[0]] * (16 - k):
            p = np.convolve(p, [1 - r, r])
        pmfs.append(p)
    result = np.zeros((2, 17, 17, 17))
    for changes in (0, 1, 2):
        paths = list(combinations(range(1, 48), changes))
        for path in paths:
            for current in (0, 1):
                high = [0, 0, 0]
                state = current ^ (changes % 2)
                for i in range(48):
                    if i in path:
                        state ^= 1
                    high[i // 16] += state
                a, b, c = [pmfs[h] for h in high]
                result[current] += np.multiply.outer(np.multiply.outer(a, b), c) / (
                    3 * len(paths)
                )
    return result[1] / result.sum(0)


class UnseenChange(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid = np.array(list(product(range(17), repeat=3)))

    def test_prefix_boundaries_and_complements(self):
        self.assertEqual(m.TEST, ((), (8,), (24,), (40,), (8, 40)))
        np.testing.assert_array_equal(m.PRIOR, np.array([2, 1, 1, 1, 1]) / 6)
        counts = [(0, 0, 0), (8, 0, 0), (16, 8, 0), (16, 16, 8), (8, 16, 8)]
        for path, expected in zip(m.TEST, counts, strict=True):
            self.assertEqual(m.pattern(path, 0), expected)
            self.assertEqual(m.pattern(path, 1), tuple(16 - n for n in expected))
        self.assertEqual(m.pattern((1, 47), 0), (15, 16, 15))
        self.assertEqual(m.pattern((16, 32), 1), (16, 0, 16))
        self.assertEqual(m.pattern((17, 18), 0), (0, 1, 0))

    def test_convolution_matches_individual_trials(self):
        q = [0.18, 0.72]
        joint = m.distribution(self.grid, q, [(5, 39)], [1])
        high = np.array([11, 16, 7])
        for current in (0, 1):
            rows = 2 * joint[:, 0, current]
            for j, h in enumerate(high if not current else 16 - high):
                true = np.ones(1)
                for p in [q[0]] * (16 - h) + [q[1]] * h:
                    true = np.convolve(true, [1 - p, p])
                got = np.bincount(self.grid[:, j], weights=rows)
                np.testing.assert_allclose(got, true, atol=0, rtol=1e-12)

    def test_full_prior_against_brute_force_on_permuted_grid(self):
        q = [0.17, 0.62]
        grid = np.random.default_rng(84).permutation(self.grid)
        got = m.robust(grid, q)
        want = brute(q)[tuple(grid.T)]
        np.testing.assert_allclose(got, want, atol=0, rtol=1e-12)
        np.testing.assert_allclose(m.robust(grid, q[::-1]), 1 - got, atol=1e-14)
        np.testing.assert_allclose(m.robust(grid, [0.35, 0.35]), 0.5, atol=1e-14)

    def test_original_r5628_law(self):
        with np.load(stream.RAW) as data:
            joint = m.distribution(
                data["grid"], data["q"], [(), (16,), (32,)], [0.5, 0.25, 0.25]
            )
            np.testing.assert_allclose(joint, data["joint"], atol=0, rtol=1e-12)
            high = joint[:, :, 1].sum(1) / joint.sum((1, 2))
            np.testing.assert_allclose(high, data["current"], atol=1e-14, rtol=0)

    def test_invalid_law_or_grid(self):
        for path in ((0,), (48,), (-1,), (7, 7), (21, 3), (3.5,)):
            with self.assertRaises(ValueError):
                m.pattern(path, 1)
        with self.assertRaises(ValueError):
            m.pattern((), 2)
        for paths, weights in (
            ([(), ()], [0.5, 0.5]),
            ([(16,)], [0.6, 0.4]),
            ([(), (12,)], [1.1, -0.1]),
            ([()], [0.5]),
        ):
            with self.assertRaises(ValueError):
                m.distribution(self.grid, [0.2, 0.8], paths, weights)
        for grid in (self.grid[:-1], np.zeros_like(self.grid), self.grid + 1):
            with self.assertRaises(ValueError):
                m.robust(grid, [0.4, 0.6])
        with self.assertRaises(ValueError):
            m.robust(self.grid, [0.1, np.nan])
