import unittest

import numpy as np
from rtm_repair_memodayresolve_verify import (
    decision,
    primary_bounds,
    reconstruct,
    stale_counts,
)

eq = np.testing.assert_array_equal


class ResolutionAudit(unittest.TestCase):
    def test_six_classes_and_last_reply(self):
        old = np.ones((1, 32), int)
        old[:, 2] = -1
        prob = np.zeros((1, 2, 2, 4, 32))
        prob[..., :4] = [0.5, 3 / 16, 3 / 16, 0.51]

        def log(seq):
            return np.tile(seq, (1, 2, 2, 4, 1))

        site = log([1, 2, 3, 4, 5, 3, 4, 5])
        copy = log([0, 0, 0, 0, 0, 1, 1, 1])
        reply = log([1, 1, 1, -1, -1, 1, 1, -1])
        t, g = reconstruct(old, prob, site, copy, reply)
        eq(g[0, 0, 0, 0, :6], np.arange(6))
        eq(
            t[:, 0, 0, 0, 0, :4],
            [[4, 8, 0, 0], [4, 6, 2, 4], [8, 8, 0, 8], [4, 4, 4, 4], [8, 8, 8, 8]],
        )
        eq(t[4, 0, 0, 0, 0, 4:6], [8, 0])
        copy[..., 6] = 0
        with self.assertRaises(AssertionError):
            reconstruct(old, prob, site, copy, reply)

    def test_group_weights_and_model_subset(self):
        scores = np.zeros((2, 10, 9, 16, 16))
        scores[0, 3, 8, 0, :3] = 1
        labels = np.ones((16, 16, 2))
        labels[..., 1] = 0
        truth = np.ones((1, 2, 32))
        truth[:, 1] = -1
        tick = np.zeros((5, 1, 2, 2, 32), int)
        tick[0, 0, 0, 0, 0] = 8
        group = np.zeros((1, 2, 2, 32), int)
        group[0, 0, 0, 0] = 4
        ctx, total, n = stale_counts(scores, labels, truth, tick, group)
        eq(n[0], [63, 0, 0, 0, 1, 0])
        eq(total[0, 1, 0, 0], [512, 0, 0, 0, 3, 0])
        eq(ctx[0, 1, 0, :, 0, 0], [17.5, 16, 16, 16, 16])
        eq(ctx[1, 1], np.full_like(ctx[1, 1], 16.0))

    def test_paired_quantiles(self):
        context = np.zeros((2, 5, 2, 5, 3, 16))
        context[1, 2, 0, 0, 1, 2] = 4
        context[1, 2, 0, 1, 2, 5] = 2
        rng = np.random.default_rng(946101)
        h = rng.integers(3, size=(4096, 3))
        c = rng.integers(16, size=(4096, 16))
        draws = (
            4 * (h == 1).sum(-1) * (c == 2).sum(-1)
            - 2 * (h == 2).sum(-1) * (c == 5).sum(-1)
        ) / 3
        eq(primary_bounds(context)[1, 2], np.quantile(draws, [0.025, 0.975]))

    def test_gates(self):
        gain = np.ones((2, 5, 2, 5))
        gain[0, 0, 0, 1] = 0.99
        gain[0, 1, 1, 1] = -1
        gain[0, 2, 1, 1] = -1.01
        bounds = np.ones((2, 5, 2))
        bounds[0, 3, 0] = 0
        hooks = np.array([True, False])
        eq(
            decision(gain, bounds, hooks, True),
            [[False, True, False, False, True], [False] * 5],
        )
        self.assertFalse(decision(gain, bounds, hooks, False).any())
