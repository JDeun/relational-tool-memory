import unittest

import numpy as np
import rtm_carry_online_budget_direct_anchor as trial


class DirectAnchorTest(unittest.TestCase):
    def test_off_restores_direct(self):
        stack = np.full((8, 2, 2), 0.4)
        stack[1] = 0.7
        stack[3] = 0.2
        raw = np.full((3, 4, 2, 2), 0.25)
        other = np.full((3, 2, 2), 0.1)
        pair = trial.combine(stack, raw, other)
        np.testing.assert_allclose(pair[:, [0, 1, 2, 3, 4, 8]], 0.7)
        other[0] = 0.4
        raw[0, 0] = 0.55
        raw[0, 3] = 0.1
        pair = trial.combine(stack, raw, other)
        np.testing.assert_allclose(pair[:, 0], 0.9)
        np.testing.assert_allclose(pair[:, 1], 0.7)
        np.testing.assert_allclose(pair[:, 4], 0.9)
        np.testing.assert_allclose(pair[:, 8], 0.6)
        np.testing.assert_allclose(stack[3], 0.2)

    def test_draws_match_across_arms(self):
        x = np.random.default_rng(1).normal(size=(4, 2, 128, 2, 2, 8))
        x[..., 1, :] = x[..., 0, :]
        p, se, valid, c = trial.estimate(x, 120)
        np.testing.assert_array_equal(p[:, 0], p[:, 1])
        np.testing.assert_array_equal(se[:, 0], se[:, 1])
        self.assertEqual(valid.sum(), 80)
        self.assertGreater(c, 0)
