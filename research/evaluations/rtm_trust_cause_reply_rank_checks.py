"""Paired cause differences use active-only weights and exclude pre-check rows."""

import unittest

import numpy as np
import rtm_trust_cause_reply_rank as rank


class ReplyRank(unittest.TestCase):
    def test_precheck_and_conditional_weight(self):
        z = np.zeros((3, 2, 4, 2))
        z[:, 0, 1, 0] = 1
        z[0, 1, 1, 0] = 0.1
        z[0, 1, 0, 0] = 0.9
        z[1, 1, 2, 1] = 1
        w = np.array([[0.0, 0.8], [0.0, 0.2]])
        z[2, 1] = 0.8 * z[0, 1] + 0.2 * z[1, 1]
        with np.errstate(divide="raise", invalid="raise"):
            result, mask = rank.conditional_weights(z, w)
        np.testing.assert_array_equal(mask, [False, True])
        np.testing.assert_allclose(result[:, 1], [2 / 7, 5 / 7], atol=1e-12, rtol=0)

    def test_ties_are_separate(self):
        data = rank.compare(np.array([1, 0, 1, 0, -1]), np.array([1, 0, 0, -1, 1]))
        self.assertEqual(
            [data[k] for k in ("agree", "bothTie", "oneTie", "opposite")], [1, 1, 2, 1]
        )
