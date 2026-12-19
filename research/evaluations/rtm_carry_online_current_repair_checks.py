"""Check delay, simultaneous arrivals and the correction state transformation."""

import unittest

import numpy as np
import rtm_carry_online_current_repair as trial


class RepairTests(unittest.TestCase):
    def test_delay(self):
        scores = np.zeros((3, 1, 8, 2))
        scores[..., 0] = 1.0
        prob = np.full((1, 8), 0.25)
        stats = np.broadcast_to([0.25, 0.2, 0.5], (1, 9, 64, 3)).copy()
        stats[:, 8, :, 2] = 0.45
        steps = np.array([[3, 5, 12, 18, 25, 38, 50, 63]])
        pred, mask = trial.restore(scores, prob, stats, steps)
        np.testing.assert_array_equal(mask[0, :9], [False] * 7 + [True, True])
        self.assertFalse(mask[0, 63])
        np.testing.assert_array_equal(pred[:, 0, 0, :7], pred[:, 2, 0, :7])
        self.assertGreater(pred[0, 1, 0, 7], 0.45)
        self.assertLess(pred[0, 2, 0, 7], 0.45)
        swapped = scores[..., ::-1]
        sign = (1 - prob) * np.tanh(swapped[..., 0] - swapped[..., 1])
        self.assertAlmostEqual(
            pred[0, 2, 0, 7], trial.apply(sign[0, 0, 1], stats[0, 8, 7])
        )
