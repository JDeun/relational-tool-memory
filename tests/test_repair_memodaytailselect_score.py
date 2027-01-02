"""Synthetic checks for matched language rates and the selection contrasts."""

import unittest

import numpy as np
import rtm_repair_memodaytailselect_score as score

eq = np.testing.assert_array_equal


class TestSelection(unittest.TestCase):
    def test_language_matched_random_expectation(self):
        en = np.arange(16) // 4 % 2 == 0
        labels = np.ones((16, 16, 2), int)
        tick = np.zeros((2, 2, 32), int)
        margin = np.zeros((2, 2, 16, 16))
        margin[:, 0, :8, en] = 1
        margin[:, 1, :, ~en] = 1
        policy = {
            "margin": margin,
            "opened": np.broadcast_to(en, (2, 4, 9, 16, 16)),
            "closed": np.zeros((2, 16, 16), bool),
        }
        context, accuracy, rate = score.contexts(
            policy, labels, tick, np.ones_like(tick)
        )
        eq(rate[0], [[0.5, 0], [0, 1]])
        eq(accuracy[0], [0.75, 0.5])
        eq(context[:, :, 0, :, :8], 16)
        eq(context[:, :, 0, :, 8:], 0)
        eq(context[:, :, 2], 16)
        eq(context[:, :, 4], 8)
        eq(context[:, :, [1, 3, 5]], 0)

    def test_distinct_twin_site_weights(self):
        tick = np.zeros((2, 2, 32), int)
        tick[0, 0, :16] = 8
        truth = np.ones_like(tick)
        truth[:, 1] = -1
        labels = np.broadcast_to([1, 0], (16, 16, 2))
        policy = {
            "margin": np.ones((2, 2, 16, 16)),
            "opened": np.zeros((2, 4, 9, 16, 16), bool),
            "closed": np.zeros((2, 16, 16), bool),
        }
        policy["opened"][:, :, 8] = True
        context, _, _ = score.contexts(policy, labels, tick, truth)
        eq(context[:, :, 0, 0], 24)
        eq(context[:, :, 0, 1], 16)
        eq(context[:, :, 3], 16)
        policy["margin"][0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            score.contexts(policy, labels, tick, truth)

    def test_constant_differences_and_cutoffs(self):
        context = np.broadcast_to(
            np.array([1, 2, 4, 0, 0.5, 2])[:, None, None], (2, 4, 6, 3, 16)
        )
        gain, ci = score.paired(context)
        eq(gain[0, 0], [8, 0, 16])
        eq(ci[..., 0], gain)
        eq(ci[..., 1], gain)
        ci[1, ..., 0, 0] = 0
        selective, improved = score.gates(np.array([[0.5, 0.5], [0.6, 0.5]]), gain, ci)
        eq(selective[0, :, 0], True)
        eq(selective[1], False)
        eq(improved[0], True)
        eq(improved[1], False)
