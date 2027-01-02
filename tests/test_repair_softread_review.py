"""Synthetic tests for the independent posterior-vote audit."""

import unittest

import numpy as np
from rtm_repair_softread_review import review


class SoftReadReview(unittest.TestCase):
    def setUp(self):
        self.slot = np.arange(128)[::-1] % 16
        self.state = np.zeros((17, 4, 2, 2, 2, 16), dtype=np.int8)
        self.prob = np.full((*self.state.shape, 4), 0.25)
        self.margin = np.zeros((2, 4, 128))
        self.off = np.zeros(128)
        self.d = np.zeros((4, 128))
        self.e = np.zeros_like(self.d)

    def run_review(self):
        return review(
            self.slot, self.prob, self.state, self.margin, self.off, self.d, self.e
        )

    def test_mixture_and_hard_choice_are_distinct(self):
        self.prob[..., 15, :] = [0.8, 0.2, 0, 0]
        self.margin[0] = -1
        self.margin[1] = np.array([1, -10, -2, -2])[:, None]
        self.state[-1, ..., 15] = 1
        votes = self.run_review()
        self.assertEqual(votes.dtype, np.int8)
        self.assertEqual(votes.shape, (17, 4, 2, 2, 2, 128, 167))
        for path, expected in [(0, [1, -1, -1, 1, 1]), (-1, [1, -1, -1, -1, -1])]:
            self.assertTrue((votes[path, ..., 0, :5] == expected).all())
        self.assertTrue((votes[..., 1, :5] == [-1, -1, -1, -1, 1]).all())
        np.testing.assert_array_equal(votes[..., 0, 5:], 0)

    def test_direct_gain_order_and_saturation(self):
        self.off[0] = -0.125
        self.d[:, 0] = 0.25
        self.e[:, 0] = -0.5
        # g=8, h=0 saturates each state before the posterior mean.
        self.prob[..., 14, :] = [0.7, 0.3, 0, 0]
        self.d[:, 1] = [0.25, -1, 0, 0]
        votes = self.run_review()
        gains = np.array([0, 0.5, 1, 2, 4, 8, 16, 32, 64])
        expected = np.sign(2 * gains[:, None] - 4 * gains - 1).ravel()
        self.assertTrue((votes[..., 0, 5:] == np.tile(expected, 2)).all())
        self.assertTrue((votes[..., 1, 5 + 45] == 1).all())
        self.assertTrue((votes[..., 1, 86 + 45] == -1).all())

    def test_ties_and_thresholds(self):
        self.margin[1, :, 0] = [1, -1, 1, -1]
        self.margin[1, :, 1] = 1e-12
        self.off[:3] = [1e-12, -1.5e-12, 2.1e-12]
        votes = self.run_review()
        np.testing.assert_array_equal(votes[..., 0, :4], 0)
        np.testing.assert_array_equal(votes[..., 1, :5], 0)
        self.assertTrue((votes[..., :3, 5] == [0, 0, 1]).all())
        self.assertTrue((votes[..., :3, 86] == [0, -1, 1]).all())

    def test_invalid_slots_states_weights_and_evidence(self):
        for x, bad in (
            (self.slot, 16),
            (self.state, -1),
            (self.prob, 0.5),
            (self.margin, np.nan),
            (self.d, np.inf),
        ):
            original = x.flat[0]
            x.flat[0] = bad
            with self.assertRaises(ValueError):
                self.run_review()
            x.flat[0] = original
