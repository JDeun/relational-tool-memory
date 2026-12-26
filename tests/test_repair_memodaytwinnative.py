"""Synthetic checks for twin-cache probabilities, labels, counts and device costs."""

import unittest

import numpy as np
import rtm_repair_memodaytwinnative_score as s

eq = np.testing.assert_array_equal


class TwinNative(unittest.TestCase):
    def test_flip_is_not_left_probability_and_half_ticks_round_to_even(self):
        old = np.tile([1, -1], (2, 16))
        prob = np.zeros((2, 2, 2, 4, 5, 32))
        prob[..., 4, :] = 1 / 16
        prob[..., 0, :] = 3 / 16
        prob[..., 3, :] = 0.625
        tick = s.left_ticks(old, prob)
        self.assertEqual(tick.shape, (3, 2, 2, 2, 4, 32))
        eq(tick[:, 0, 1, 0, 1, :2], [[8, 0], [6, 2], [3, 5]])
        prob[0, 0, 0, 0, 4, 2] = np.nan
        with self.assertRaises(ValueError):
            s.left_ticks(old, prob)

    def test_expanded_labels_and_old_endpoints(self):
        rng = np.random.default_rng(51)
        scores = rng.integers(-1, 2, (2, 10, 9, 16, 16))
        scores[:, 9] = scores[:, 0]
        labels = rng.integers(2, size=(16, 16, 2))
        old = rng.choice([-1, 1], size=(4, 32))
        truth = rng.choice([-1, 1], size=(4, 2, 32))
        tick = rng.integers(9, size=(3, 2, 4, 2, 4, 32))
        hits, ctxt, split = s.counts(scores, labels, tick, old, truth)
        eq(ctxt.sum(-1), hits[..., 1].mean(-1))
        eq(split.sum((-1, -2)), hits[..., 1].mean((-1, -2)))
        for model, arm in ((0, 0), (1, 9), (1, 4)):
            totals = np.zeros((2, 2))
            for i, twin in np.ndindex(4, 2):
                for site in range(32):
                    c = site % 16
                    j = (
                        8 * int(old[i, site] > 0)
                        if arm == 9
                        else tick[1, 0, i, twin, 1, site]
                    )
                    target = int(truth[i, twin, site] < 0)
                    for item, (left, right) in enumerate(labels[c]):
                        correct = (scores[model, arm, j, c, item] > 0) == (left, right)[
                            target
                        ]
                        totals[item // 4 % 2, int(left != right)] += correct
            eq(split[model, 1, 0, arm], totals / 8)

    def test_paired_draws_keep_two_axes_together(self):
        c = np.arange(2 * 4 * 16).reshape(2, 4, 16).astype(float)
        c[1] **= 2
        gain, ci = s.contrasts(c)
        rng = np.random.default_rng(946101)
        histories = rng.integers(4, size=(4096, 4))
        contexts = rng.integers(16, size=(4096, 16))
        gap = c[0] - c[1]
        draws = gap[histories[:, :, None], contexts[:, None, :]]
        eq(gain, [0, gap.sum() / 4])
        eq(ci[0], [0, 0])
        eq(ci[1], np.percentile(draws.sum((1, 2)) / 4, [2.5, 97.5]))

    def test_costs_follow_stale_dp_ticks_and_ignore_other_regimes(self):
        ns = np.ones((2, 16, 9, 3, 3), np.int64)
        ns[..., 0] = 1_000_000
        ns[..., 1] = 500_000
        ns[:, 1, 5, :, 0] = 2_000_000
        ns[:, 2, 8, :, 2] = 100
        tick = np.full((3, 2, 4, 2, 4, 32), 8)
        tick[0, 0, :, :, 1] = 5
        mean = np.full((2, 3, 2, 10), 340.0)
        timing, cost, rate, resources = s.costs(ns, tick, mean)
        eq(timing[0, 0, 1:], [1, 1, 0.5, 100])
        eq(cost, np.broadcast_to([34, 16, 1], (2, 6, 3)))
        eq(rate, 10000)
        self.assertFalse(resources.any())

    def test_post_shift_is_required_for_both_gates(self):
        gains = np.full((2, 3, 2, 10), 8.0)
        ci = np.ones((*gains.shape, 2))
        resources = np.ones((2, 5), bool)
        gains[:, 0, 1, 1] = [-1, -1.1]
        resources[0, 0] = False
        effective, superior, efficient = s.gates(gains, ci, resources, True)
        eq(effective, [True, True])
        eq(superior, [True, False])
        eq(efficient, [False, False])
        self.assertFalse(np.any(s.gates(gains, ci, resources, False)))
