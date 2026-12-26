"""Synthetic checks of source-pair votes and one-bit information costs."""

import unittest
from itertools import product

import numpy as np
import rtm_carry_online_budget_confirmation_source_profile_cost as m


def brute(p, truth, price):
    mass = np.array([[0.88, 0.12], [0.12, 0.88]])
    learned = mass * np.array([1 - p, p])[:, None]
    actual = mass * np.array([1 - truth, truth])[:, None]
    posterior = learned[1] / learned.sum(0)
    label = np.arange(2)[:, None]
    inspect = (learned * (label - posterior) ** 2).sum() + price < p * (1 - p)
    before = (actual * (label - p) ** 2).sum()
    after = (actual * (label - posterior) ** 2).sum() if inspect else before
    return before, inspect, after, after + price * inspect


class ProfileCost(unittest.TestCase):
    def setUp(self):
        self.ref = np.tile([0, 1], 16)

    def test_vote_and_oracle_against_all_four_pair_outcomes(self):
        by_truth = np.zeros((5, 2))
        for same, *errors in product((0, 1), repeat=5):
            count = sum(e ^ (1 - same) for e in errors)
            prob = 0.5 * np.prod([0.25 if e else 0.75 for e in errors])
            by_truth[count, same] += prob
        weight = by_truth.sum(1)
        vote, oracle = m.controls(self.ref)
        self.assertEqual(vote.shape, (5, 32))
        self.assertEqual(oracle.shape, vote.shape)
        np.testing.assert_array_equal(m.WEIGHTS, weight)
        self.assertEqual(weight.sum(), 1)
        np.testing.assert_allclose(oracle[:, 1], by_truth[:, 1] / weight)
        np.testing.assert_allclose(oracle[:, 0], by_truth[:, 0] / weight)
        np.testing.assert_array_equal(vote[:, 1], np.linspace(1, 0, 5))
        np.testing.assert_array_equal(vote[:, 0], np.linspace(0, 1, 5))

    def test_exact_risks_and_optimal_oracle(self):
        vote, oracle = m.controls(self.ref)
        p = np.random.default_rng(868).random((2, 3, 5, 32))
        p[0, 0] = vote
        p[1, 1] = oracle
        table = m.score(p, self.ref)
        self.assertEqual(table.shape, (2, 3, 5, 32, 2, 4))
        self.assertEqual(table.dtype, np.float64)
        for j, i, k in np.ndindex(5, 32, 2):
            expected = brute(p[1, 2, j, i], oracle[j, i], m.PRICES[k])
            np.testing.assert_allclose(
                table[1, 2, j, i, k], expected, rtol=0, atol=1e-14
            )
        best = m.score(oracle, self.ref)
        self.assertTrue((table[..., 3] >= best[..., 3] - 1e-14).all())
        np.testing.assert_allclose(best[..., 0, 0], oracle * (1 - oracle), atol=1e-14)
        np.testing.assert_array_equal(table[..., 1, 1], 0)
        np.testing.assert_array_equal(table[..., 1, 2], table[..., 1, 0])
        np.testing.assert_array_equal(best[2, :, 0, 1], 1)
        np.testing.assert_allclose(best[2, :, 0, 2], 0.12 * 0.88)

    def test_inspect_only_above_price_and_ignore_truth_during_decision(self):
        gain = 0.25 - 0.12 * 0.88
        prices = np.array([np.nextafter(gain, 0), gain, np.nextafter(gain, 1)])
        action, zero, one = m._decision(np.array([0.5]), prices)
        np.testing.assert_array_equal(action, [[True, False, False]])
        np.testing.assert_allclose([zero[0], one[0]], [0.12, 0.88])
        p = np.broadcast_to(np.linspace(0, 1, 32), (5, 32))
        x = m.score(p, self.ref)
        y = m.score(p, 1 - self.ref)
        np.testing.assert_array_equal(x[..., 1], y[..., 1])
        np.testing.assert_array_equal(x[:, [0, -1], :, 1], 0)
        self.assertFalse(np.array_equal(x[..., 0], y[..., 0]))

    def test_reversing_reference_and_predictions(self):
        vote, oracle = m.controls(self.ref)
        flipped_vote, flipped_oracle = m.controls(1 - self.ref)
        np.testing.assert_array_equal(flipped_vote, vote[::-1])
        np.testing.assert_array_equal(flipped_oracle, oracle[::-1])
        p = np.random.default_rng(31).uniform(size=(5, 32))
        np.testing.assert_allclose(
            m.score(p, self.ref), m.score(1 - p, 1 - self.ref), atol=1e-14, rtol=0
        )

    def test_invalid_inputs(self):
        p = np.full((5, 32), 0.5)
        for wrong in (p[:, 1:], p[:4], p.astype(np.float32), -p, p * 3, p * np.nan):
            with self.assertRaises(ValueError):
                m.score(wrong, self.ref)
        for ref in (self.ref[:-1], self.ref.astype(float), -self.ref, self.ref * 2):
            with self.assertRaises(ValueError):
                m.controls(ref)
            with self.assertRaises(ValueError):
                m.score(p, ref)


if __name__ == "__main__":
    unittest.main()
