import unittest

import numpy as np
import rtm_carry_online_budget_paired_anchor as trial


class AnchorTest(unittest.TestCase):
    def test_anchor_and_sham_loss(self):
        stack = np.full((8, 2, 3), 0.6)
        stack[1] = 0.9
        stack[3] = 0.4
        raw = np.full((3, 2, 2, 3), 0.2)
        pair = trial.forecasts(stack, raw)
        np.testing.assert_allclose(pair[:, :4], 0.4)
        np.testing.assert_allclose(pair[:, 4], 0.9)
        np.testing.assert_array_equal(pair[0, 5:], stack[5:])
        raw[1, 0] = 0.5
        pair = trial.forecasts(stack, raw)
        y = np.ones_like(stack[0])
        out = trial.score(y, stack[5], pair)
        np.testing.assert_allclose(pair[:, 0], 0.3)
        np.testing.assert_allclose(pair[:, 2], 0.4)
        np.testing.assert_allclose(out[3], 0.16 - (0.4**2 + 0.7**2) / 2)
        np.testing.assert_allclose(out[5], 0)

    def test_common_offset_drops_out(self):
        rng = np.random.default_rng(85)
        stack = rng.uniform(0.1, 0.9, (8, 2, 4))
        raw = rng.uniform(0, 0.7, (3, 2, 2, 4))
        z = trial.forecasts(stack, raw)
        np.testing.assert_allclose(z, trial.forecasts(stack, raw + 0.15), atol=1e-14)
        self.assertTrue(((z >= 0) & (z <= 1)).all())
