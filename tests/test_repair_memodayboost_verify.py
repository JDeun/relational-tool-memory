import unittest

import numpy as np
from rtm_repair_memodayboost_verify import amplified, contexts, intervals, masks

eq = np.testing.assert_array_equal


class BoostVerification(unittest.TestCase):
    def test_neutral_and_tolerance(self):
        raw = {
            "highError": np.zeros((16, 3, 2)),
            "delta": np.ones((3, 4)),
            "high": np.ones((2, 3, 4)),
            "z": np.ones((2, 4)),
        }
        self.assertFalse(amplified(raw))
        raw["delta"][1] = 0
        raw["highError"][0, 1, 0] = 0.001
        self.assertTrue(amplified(raw))
        raw["highError"][0, 1, 0] = 0.0011
        self.assertFalse(amplified(raw))
        raw["highError"][0, 1, 0] = -1
        with self.assertRaises(ValueError):
            amplified(raw)

    def test_twins_and_policy_routing(self):
        pred = np.zeros((2, 8, 9, 16, 16))
        high = np.zeros((2, 8, 3, 16, 16))
        tick = np.zeros((5, 1, 2, 2, 4, 32), int)
        tick[0, :, :, 0] = 8
        tick[1] = 3
        tick[3] = 4
        tick[4] = 8
        truth = np.ones((1, 2, 32), int)
        truth[:, 1] = -1
        labels = np.zeros((16, 16, 2))
        labels[..., 0] = 1
        high[1, 0, 2, 0, :4] = 1
        high[1, 1, 2, 0, :1] = 1
        pred[1, 0, 3, 0, :5] = 1
        pred[1, 0, 8, 0, :3] = 1
        pred[1, 7, 8, 0, :8] = 1
        pred[1, 1, 8, 0, :2] = 1
        pred[1, 1, 3, 0, :6] = 1
        ctx, groups = contexts(pred, high, tick, truth, labels)
        eq(
            ctx[1, 0, [0, 1, 8, 9, 10, 15, 16, 17, 18], 0, 0],
            [20, 19, 12, 16, 16, 24, 17, 18, 16],
        )
        self.assertTrue((ctx[0] == 16).all())
        eq(groups[..., 0], np.zeros_like(groups[..., 0]))
        eq(groups[..., 1], ctx.sum((-1, -2)) * 2)
        tick[0, 0, 0, 0, 0, 3] = 4
        with self.assertRaises(AssertionError):
            contexts(pred, high, tick, truth, labels)

    def test_bootstrap(self):
        ctx = np.zeros((2, 2, 25, 2, 16))
        ctx[1, 0, 1, 1, 3] = 8
        ctx[1, 0, 10, 0, 2] = 5
        ci, hard = intervals(ctx)
        rng = np.random.default_rng(946101)
        h = rng.integers(2, size=(4096, 2))
        c = rng.integers(16, size=(4096, 16))
        ones = 8 * (h == 1).sum(-1) * (c == 3).sum(-1)
        tens = 5 * (h == 0).sum(-1) * (c == 2).sum(-1)
        eq(hard[1, 0], np.quantile((ones - tens) / 2, [0.025, 0.975]))
        eq(ci[1, 0, 1], np.quantile(-ones / 2, [0.025, 0.975]))

    def test_improvement_and_superiority_are_distinct(self):
        gain = np.full((2, 2, 25), 8.0)
        gain[0, 1, 16] = -1.01
        gain[1, 0, 7] = 7.99
        bounds = np.ones((2, 2, 25, 2))
        hard = np.ones((2, 2))
        hard[0, 1] = -1
        hard_ci = np.ones((2, 2, 2))
        hard_ci[1, 0, 0] = 0
        passed = masks(gain, bounds, hard, hard_ci, True)
        eq(passed["replicated"], [True, False])
        eq(passed["improved"], [False, True])
        self.assertFalse(passed["superior"].any())
        self.assertFalse(
            any(x.any() for x in masks(gain, bounds, hard, hard_ci, False).values())
        )
