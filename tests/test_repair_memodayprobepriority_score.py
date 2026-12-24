import unittest

import numpy as np
from rtm_repair_memodayprobepriority_data import priority
from rtm_repair_memodayprobepriority_score import outcomes


class PriorityOrder(unittest.TestCase):
    def test_priority(self):
        scores = np.ones((2, 26, 3, 16, 16))
        scores[:, 5, 2, :, :4] = -1.0
        prob = np.full((2, 16, 16), 0.75)
        np.testing.assert_array_equal(priority(prob, scores), 3.0)
        prob[0, 0, 0] = 1.3
        with self.assertRaises(ValueError):
            priority(prob, scores)

    def test_order_effect(self):
        old = np.ones((2, 32), np.int8)
        truth = np.ones((2, 2, 32))
        labels = np.zeros((16, 16, 2), bool)
        labels[..., 0] = True
        scores = np.ones((2, 26, 3, 16, 16))
        scores[:, :, 0] = -1
        ticks = np.zeros((3, 2, 2, 2, 4, 32), np.uint8)
        ticks[1] = 8
        ctx, r = outcomes(ticks, old, scores, truth, labels)
        self.assertTrue(r)
        np.testing.assert_array_equal(ctx[0, :, 0], 32)
        np.testing.assert_array_equal(ctx[1, :, 0], 0)
        np.testing.assert_array_equal(ctx[:, :, 2], 32)
        np.testing.assert_array_equal(ctx[:, :, 1], 0)
        ticks[1, 0, 1, 1, 3, 0] = 0
        self.assertFalse(outcomes(ticks, old, scores, truth, labels)[1])
