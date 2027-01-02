"""Synthetic reference policies for R5689. No research archives are needed."""

import unittest
from math import comb

import numpy as np
import rtm_carry_online_budget_confirmation_source_pair_stop_audit as m


def fixed(depth):
    actions = np.zeros((9, 9, 13), dtype=bool)
    for d in range(depth):
        actions[d, :, : 5 + d] = True
    return actions


def binomial(n, q):
    return np.array([comb(n, i) * q**i * (1 - q) ** (n - i) for i in range(n + 1)])


class TestPairStopAudit(unittest.TestCase):
    def test_fixed_depths_including_no_and_all_inspections(self):
        policy = np.stack([fixed(d) for d in range(9)])
        rates = [0.05, 0.25, 0.5, 0.77, 0.99]
        mass = m.flow(policy, rates)
        self.assertEqual(mass.shape, (9, 2, 5, 9, 9, 13))
        self.assertEqual(mass.dtype, np.float64)
        for depth, regime, r in np.ndindex(9, 2, len(rates)):
            q = rates[r]
            expected = np.zeros((9, 9, 13))
            expected[depth, :, : 5 + depth] = np.outer(
                binomial(8, 1 - q if regime else q), binomial(4 + depth, q)
            )
            np.testing.assert_allclose(
                mass[depth, regime, r], expected, atol=1e-14, rtol=0
            )

    def test_stop_on_first_recent_hit_or_old_threshold(self):
        # Inspect only if the initial recent history has no hits and i<5.
        policy = np.zeros((1, 9, 9, 13), dtype=bool)
        policy[0, :8, :5, 0] = True
        rates = np.array([0.13, 0.61])
        mass = m.flow(policy, rates)
        for regime, r in np.ndindex(2, 2):
            q = rates[r]
            old = binomial(8, 1 - q if regime else q)
            expected = np.zeros((9, 9, 13))
            expected[0, :, :5] = np.outer(old, binomial(4, q))
            expected[0, :5, 0] = 0
            for d in range(1, 9):
                expected[d, :5, 1] = old[:5] * (1 - q) ** (3 + d) * q
            expected[8, :5, 0] = old[:5] * (1 - q) ** 12
            np.testing.assert_allclose(mass[0, regime, r], expected, atol=1e-14, rtol=0)

    def test_conditional_paths_merge_without_continuing_after_stop(self):
        # Only the initial count 2 continues. One hit stops at depth 1,
        # leaving only the path miss-hit at depth 2 with three total hits.
        policy = np.zeros((1, 9, 9, 13), bool)
        policy[0, :2, :, 2] = True
        policy[0, 3:8, :, 2] = True  # unreachable
        mass = m.flow(policy, [0.75])
        expected = binomial(4, 0.75)[2]
        self.assertAlmostEqual(mass[0, 0, 0, 1, :, 3].sum(), expected * 0.75)
        self.assertAlmostEqual(mass[0, 0, 0, 2, :, 3].sum(), expected * 0.25 * 0.75)
        np.testing.assert_array_equal(mass[..., 3:, :, :], 0)
        np.testing.assert_array_equal(mass[0, 0], mass[0, 1, :, :, ::-1])

    def test_hit_miss_complement_for_arbitrary_policies(self):
        rng = np.random.default_rng(95)
        policy = (rng.random((4, 9, 9, 13)) < 0.7) & fixed(8)
        reverse = np.zeros_like(policy)
        for d in range(9):
            reverse[:, d, :, : d + 5] = policy[:, d, ::-1, d + 4 :: -1]
        rates = np.array([0.25, 0.375, 0.875])
        original = m.flow(policy, rates)
        other = m.flow(reverse, 1 - rates)
        for d in range(9):
            np.testing.assert_allclose(
                original[..., d, :, : d + 5],
                other[..., d, ::-1, d + 4 :: -1],
                atol=1e-15,
                rtol=0,
            )
            np.testing.assert_array_equal(original[..., d, :, d + 5 :], 0)
        np.testing.assert_allclose(original.sum((-3, -2, -1)), 1, atol=1e-14, rtol=0)

    def test_invalid_policies_and_rates(self):
        good = fixed(4)[None]
        wrong = good.copy()
        wrong[0, 0, 1, 5] = True
        terminal = good.copy()
        terminal[0, 8, 2, 0] = True
        for p in (wrong, terminal, good[0], good[:, :, :8], good[:0], good.astype(int)):
            with self.assertRaises(ValueError):
                m.flow(p, [0.6])
        for q in ([], 0.1, [[0.2]], [0], [1.0], [-0.2], [np.nan], [np.inf]):
            with self.assertRaises(ValueError):
                m.flow(good, q)


if __name__ == "__main__":
    unittest.main()
