"""Synthetic R7347 checks for sign voting, routing and cohort-specific decisions."""

import unittest

import numpy as np
from rtm_repair_rulefactor_counts import _passes, reduce_votes


class RuleFactorCounts(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7347)
        self.index = rng.permutation(np.array(list(np.ndindex(8, 2, 2, 4)))[:, :3])
        self.chosen = rng.permutation(np.tile(np.arange(4), 4))
        self.target = 1 - 2 * self.index[:, 2]
        self.scores = np.zeros((4, 4, 2, 128, 5))

    def test_cutoff_and_ties(self):
        tiny = np.nextafter(1e-12, 1.0)
        self.scores[:] = self.target[:, None] * [0, -1e-12, 1e-12, -tiny, tiny]
        result = reduce_votes(self.index, self.chosen, self.scores)
        groups = result["groups"]
        self.assertEqual(groups.shape, (4, 3, 8, 2, 5))
        self.assertEqual(result["gaps"].shape, (4, 3, 8, 3))
        self.assertEqual(result["passed"].dtype.kind, "b")
        np.testing.assert_allclose(
            groups, np.broadcast_to([0.5, 0.5, 0.5, 0, 1], groups.shape)
        )
        np.testing.assert_array_equal(result["passed"], [False, False, True])

    def test_environment_mixture(self):
        self.scores[:] = -self.target[:, None]
        self.scores[:, 0, 0, :, 0] = self.target
        self.scores[:, 1, 1, :, 1] = self.target
        self.scores[:, 2:, 0, :, 2] = self.target
        self.scores[:, :, 1, :, 3] = self.target
        self.scores[:, 0, :, :, 4] = self.target
        groups = reduce_votes(self.index, self.chosen, self.scores)["groups"]
        for i, p in enumerate((0.25, 0.50, 0.70, 0.95)):
            for j, e in enumerate((0.05, 0.20, 0.35)):
                u = (1 - p) / 3
                expected = [p * (1 - e), u * e, 2 * u * (1 - e), e, p]
                np.testing.assert_allclose(
                    groups[i, j],
                    np.broadcast_to(expected, (8, 2, 5)),
                    atol=1e-14,
                    rtol=0,
                )

    def test_slot_routing_and_cohorts(self):
        # Within grammar only the selected probe works. Other candidates are
        # wrong with much larger margins. Uniform voting averages their credit.
        for t, (g, lng, _) in enumerate(self.index):
            correct = self.target[t]
            if g < 6:
                self.scores[:, :, :, t, 3] = -correct
                self.scores[self.chosen[2 * g + lng], :, :, t, 3] = 0.01 * correct
                self.scores[:, :, :, t, 4] = -correct
            else:
                self.scores[:, :, :, t, 2] = correct
                self.scores[:, :, :, t, 4] = correct
        result = reduce_votes(self.index, self.chosen, self.scores)
        gaps = result["gaps"]
        expected = np.array([[0.5, 0.75, -1]] * 6 + [[-0.5, 0, 0.5]] * 2)
        np.testing.assert_allclose(gaps, np.broadcast_to(expected, gaps.shape))
        np.testing.assert_array_equal(result["passed"], [True, True, True])
        self.scores[:, :, :, self.index[:, 0] == 7, 4] = 0
        result = reduce_votes(self.index, self.chosen, self.scores)
        np.testing.assert_array_equal(result["passed"], [True, True, False])

    def test_inclusive_bars_and_strict_omissions(self):
        good = np.full((4, 3, 6), 0.01 - 0.5e-12)
        self.assertTrue(_passes(good))
        self.assertFalse(_passes(good - 1e-12))
        one = np.zeros_like(good)
        one[..., 0] = 1
        self.assertFalse(_passes(one + 1e-12))
        self.assertTrue(_passes(one + 2e-12))
        worst = np.full_like(good, 0.1)
        worst[3, 0, :] = -0.01 - 0.5e-12
        self.assertTrue(_passes(worst))
        worst[3, 0, :] -= 1e-12
        self.assertFalse(_passes(worst))

    def test_invalid(self):
        for v in (1.1, -1.1, np.nan):
            self.scores.flat[0] = v
            with self.assertRaises(ValueError):
                reduce_votes(self.index, self.chosen, self.scores)
        self.scores.fill(0)
        with self.assertRaises(ValueError):
            reduce_votes(self.index, self.chosen, self.scores[:3])
        with self.assertRaises(ValueError):
            reduce_votes(self.index, self.chosen[:15], self.scores)
        with self.assertRaises(ValueError):
            reduce_votes(self.index, self.chosen + 1, self.scores)
        self.index[0, 0] ^= 1
        with self.assertRaises(ValueError):
            reduce_votes(self.index, self.chosen, self.scores)
