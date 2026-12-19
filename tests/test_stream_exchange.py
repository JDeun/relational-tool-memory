import unittest

import numpy as np
import rtm_carry_online_budget_stream_exchange as exchange


class ExchangeTest(unittest.TestCase):
    def test_each_other_tool_once(self):
        p = np.zeros((8, 3, 4))
        p[1, :, 2:] = 0.5
        p[5] = 1
        shifted = exchange.rotate(p)
        self.assertFalse(shifted[:, 1].any())
        self.assertFalse(shifted[:, 5].any())
        np.testing.assert_array_equal(shifted[:, :4, :, :2], False)
        np.testing.assert_array_equal(shifted[:, :4, :, 2:].sum(1), 1)
        np.testing.assert_array_equal(shifted[:, 4:].sum(1), 1)

    def test_loss_average(self):
        rng = np.random.default_rng(10)
        h = rng.integers(0, 256, (8, 6, 4))
        b = rng.integers(0, 9, h.shape)
        w = exchange.gate.pairs.allocation(rng.normal(size=h.shape))
        p = np.repeat(rng.random((8, 6, 2)), 2, axis=-1)
        shifted = exchange.rotate(p)
        weights = exchange.gate.compress(h, b, w, shifted)
        gain = rng.normal(size=(21, 256, 9))
        weights[1] = weights[1:].mean(0)
        got = exchange.gate.weighted(gain, weights)[0].sum()
        expected = np.mean(
            [
                (np.where(use, gain[0, h, b], gain[13, h, b]) * w).sum() / 6
                for use in shifted
            ]
        )
        self.assertAlmostEqual(got, expected)
