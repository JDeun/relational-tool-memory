import unittest
from collections import defaultdict
from itertools import product
from math import comb

import numpy as np
import rtm_carry_online_budget_confirmation_source_cause_law as m


def enumerate_trials(w):
    """Expand individual draws while pooling sequences with the same counts."""
    hist = {(0, 0, 0, 0): 1.0}
    for _ in range(16):
        updated = defaultdict(float)
        for counts, mass in hist.items():
            for j, prob in enumerate(w):
                new = list(counts)
                new[j] += 1
                updated[tuple(new)] += mass * prob
        hist = updated
    return hist


class CauseLaw(unittest.TestCase):
    def setUp(self):
        self.grid = m.grid()
        self.ms = [0.17, 0.63]
        self.tv = [(0.8, 0.2), (0.3, 0.4)]
        self.w = m.worlds(self.ms, self.tv)

    def test_grid_order_and_world_axes(self):
        expected = [row for row in product(range(17), repeat=4) if sum(row) == 16]
        self.assertEqual(self.grid.shape, (969, 4))
        self.assertEqual(self.grid.dtype, np.int64)
        np.testing.assert_array_equal(self.grid, expected)
        self.assertEqual(self.w.dtype, np.float64)
        for i, (rate, (t, v)) in enumerate(product(self.ms, self.tv)):
            a, b, c, d = self.w[i]
            self.assertAlmostEqual(a + b + c + d, 1)
            self.assertAlmostEqual(b + c, rate)
            self.assertAlmostEqual(c / (b + c), t)
            self.assertAlmostEqual(d / (a + d), v)

    def test_conditional_matches_sequence_enumeration(self):
        counts = np.random.default_rng(31).permutation(self.grid)
        probs = m.likelihood(counts, self.w)
        joint, full, marginal = m.conditional(counts, self.w, probs)
        self.assertEqual(probs.shape, (4, 969))
        ref = np.zeros((969, 4))
        for j, world in enumerate(self.w):
            distribution = enumerate_trials(world)
            mass = np.array([distribution[tuple(row)] for row in counts])
            np.testing.assert_allclose(probs[j], mass, rtol=1e-12, atol=0)
            ref += np.outer(mass, world) / 4
        np.testing.assert_allclose(joint, ref, rtol=1e-12, atol=0)
        np.testing.assert_allclose(joint.sum(0), self.w.mean(0), rtol=0, atol=1e-13)
        np.testing.assert_allclose(
            full, ref / ref.sum(1, keepdims=True), atol=1e-13, rtol=0
        )
        for k in range(17):
            rows = counts[:, 1] + counts[:, 2] == k
            weights = [
                comb(16, k) * p**k * (1 - p) ** (16 - k)
                for p in self.ms
                for _ in self.tv
            ]
            expected = np.average(self.w, axis=0, weights=weights)
            np.testing.assert_allclose(
                marginal[rows],
                np.broadcast_to(expected, (rows.sum(), 4)),
                atol=1e-13,
                rtol=0,
            )

    def test_mismatch_alone_never_identifies_hidden_composition(self):
        w = m.worlds([0.23], [(0.01, 0.9), (0.99, 0.1)])
        probs = m.likelihood(self.grid, w)
        _, full, marginal = m.conditional(self.grid, w, probs)
        np.testing.assert_allclose(
            marginal, np.broadcast_to(w.mean(0), marginal.shape), rtol=0, atol=1e-13
        )
        self.assertGreater(np.ptp(full[:, 3]), 0.5)
        for k in range(17):
            rows = self.grid[:, 1] + self.grid[:, 2] == k
            self.assertAlmostEqual(probs[0, rows].sum(), probs[1, rows].sum())
        with self.assertRaises(ValueError):
            m.conditional(self.grid, w, probs[::-1])

    def test_boundary_probabilities_and_unsupported_rows(self):
        w = np.eye(4)
        probs = m.likelihood(self.grid, w)
        np.testing.assert_array_equal(probs, (self.grid.T == 16).astype(float))
        with self.assertRaises(ValueError):
            m.conditional(self.grid, w, probs)

    def test_invalid_inputs(self):
        for rates, tv in (
            ([], self.tv),
            ([0.4], [0.2]),
            ([1.2], self.tv),
            (self.ms, [[0.2, np.nan]]),
        ):
            with self.assertRaises(ValueError):
                m.worlds(rates, tv)
        for counts, w in (
            (self.grid[:-1], self.w),
            (np.repeat(self.grid[:1], 969, axis=0), self.w),
            (self.grid + 1, self.w),
            (self.grid.astype(float), self.w),
            (self.grid, self.w * 0.5),
            (self.grid, self.w * np.nan),
        ):
            with self.assertRaises(ValueError):
                m.likelihood(counts, w)


if __name__ == "__main__":
    unittest.main()
