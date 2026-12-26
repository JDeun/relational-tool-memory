"""Validate order pairing and the order of averaging."""

import unittest

import numpy as np
import rtm_carry_order_score as check


class OrderChecks(unittest.TestCase):
    def test_different_orders(self):
        seq = check.study.orders()
        self.assertEqual(len(set(map(tuple, seq))), 16)
        np.testing.assert_array_equal(seq, check.study.orders())

    def test_aggregate_after_loss(self):
        draws = np.ones((2, 384))
        y = np.zeros((3, 128, 1))
        p = np.zeros((16, *y.shape))
        p[:8] = 1
        losses = (p - y) ** 2
        mask = np.ones_like(y, dtype=bool)
        result = check.summary(losses, mask, draws)
        self.assertEqual(result["positive"], 8)
        self.assertEqual(result["negative"], 0)
        self.assertEqual(result["paired"]["mean"], 0.5)
        self.assertNotEqual(
            result["paired"]["mean"], float(((p.mean(0) - y) ** 2).mean())
        )
