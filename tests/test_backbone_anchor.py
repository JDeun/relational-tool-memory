import unittest

import numpy as np
import rtm_carry_online_budget_backbone_anchor as run


class BackboneAnchorTest(unittest.TestCase):
    def test_control_columns(self):
        stack = np.full((8, 3, 4), 0.2)
        stack[3] = 0.5
        x = np.full((3, 4, 3, 4), 0.4)
        x[0, 0] = 0.7
        x[0, 1] = 0.1
        x[0, 3] = 1
        pair = run.combine(stack, x)
        self.assertEqual(pair.shape, (2, 9, 3, 4))
        for col, v in [(0, 0.7), (1, 0.5), (2, 0.3), (4, 0.2), (8, 0.9)]:
            np.testing.assert_allclose(pair[:, col], v)
        x[1, 2] = 1
        with self.assertRaises(AssertionError):
            run.combine(stack, x)

    def test_paired_draws(self):
        x = np.random.default_rng(1).normal(size=(4, 2, 128, 2, 4, 8))
        x[:, :, :, 1] = x[:, :, :, 0]
        x[..., 2, :] = x[..., 0, :]
        x[..., -1] = 0
        mu, se, valid, c = run.bands(x, 80)
        np.testing.assert_allclose(mu[-1], x.mean((0, 1, 2, 3)), rtol=0, atol=1e-14)
        self.assertFalse(valid[..., -1].any())
        np.testing.assert_array_equal(se[0], se[1])
        np.testing.assert_array_equal(se[:, 0], se[:, 2])
        self.assertGreater(c, 0)
