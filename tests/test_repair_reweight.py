"""Synthetic counterfactuals for the crossed reweight study."""

import unittest

import numpy as np
import rtm_repair_reweight_split as split

score = split.score
channel = score.channel


class TestReweight(unittest.TestCase):
    def test_signed_channel(self):
        r = np.array([0.75, -0.3, 0.05, -0.1, 0.0])
        e = np.array([-0.3, 0.6, -0.4, 0.52, -0.03])
        for a in (-1.0, -0.4, 0.0, 0.7, 1.0):
            x = channel.orient(r, e, a)
            positive = (1 + r) * (1 + a * e)
            negative = (1 - r) * (1 - a * e)
            expected = (positive - negative) / (positive + negative)
            np.testing.assert_allclose(x.sum(-1), expected, atol=1e-13)
            np.testing.assert_array_equal(x[:, 1], r)
            np.testing.assert_array_equal(x, -channel.orient(-r, -e, a))
        np.testing.assert_array_equal(channel.orient(r, e, 0.0)[:, 0], 0)
        with self.assertRaises(ValueError):
            channel.orient(np.array([1.0]), np.array([-1.0]), 1.0)

    def test_held_branch_only(self):
        # One known positive and one negative rule at different base rates.
        # Outcome of action zero equals the target, action one its complement.
        z = {"target": np.array([[0, 1]])}
        reply = np.array([[0, 1], [1, 0]])
        cell = score.branch_mass(z, reply, np.array([[0.3, 0.7]]))
        pick = np.array([[[[1.0, 0.0]], [[0.25, 0.75]]]])
        branch = np.array([[[[[0, 1], [2, 3]]], [[[3, 2], [1, 0]]]]])
        v = {"part": np.arange(4), "map0": branch, "pick0": pick}
        out = score.table(v, 0, cell)
        np.testing.assert_allclose(out[0, 0, 0], [[0.3, 0], [0, 0.7], [0, 0], [0, 0]])
        np.testing.assert_allclose(
            out[0, 1, 0], [[0.075, 0], [0, 0.175], [0, 0.525], [0.225, 0]]
        )
        np.testing.assert_allclose(out[0, :, 0, ::-1], out[0, :, 1])
        branch[0, 0, 0, 0, 0] = -1
        with self.assertRaises(ValueError):
            score.table(v, 0, cell)

    def test_population_shift_does_not_refit(self):
        rng = np.random.default_rng(8)
        for n in score.history.COUNTS:
            x = rng.random((2, 2, 3, 2, n + 1, 2, 2))
            expected = split.independent(x, n)
            y = score.integrate(x, n, split.GRID)
            np.testing.assert_allclose(y, expected, atol=1e-13, rtol=0)
            for j, r in enumerate(split.GRID):
                solo = score.integrate(x, n, np.array([r]))
                np.testing.assert_allclose(
                    solo[:, :, :, 0], expected[:, :, :, j], atol=1e-13
                )

    def test_matched_gates_and_history_groups(self):
        rates = np.full((2, 2, 14, 2, 8, 2, 2), 0.61)
        rates[:, :, 0, :, :, 0, 1] = 0.62
        rates[:, :, 0, :, :, 1, 1] = 0.645
        rates[:, :, 11, :, :, 1, 1] = 0.655
        self.assertTrue(score.gates(rates)["changeChecks"].all())
        self.assertTrue(score.gates(rates)["checks"].all())
        self.assertTrue(split.reverse.compare(rates)["pairedChecks"].all())
        rates[1, 0, 2, 1, :, 1, 1] = 0.64
        rates[0, 1, 12, 1, :, 1, 1] = 0.653
        rates[0, 0, 0, 1, 0, 0, 1] = 0.604
        self.assertFalse(score.gates(rates)["checks"][1, 0, 1, 1])
        self.assertFalse(score.gates(rates)["changeChecks"][0, 0, 1, 0, 1])
        self.assertFalse(split.reverse.compare(rates)["pairedChecks"][0, 1, 1, 2])
        self.assertTrue(score.gates(rates)["checks"][:, :, 0].all())
