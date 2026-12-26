"""Synthetic unit checks, without any Dory captures."""

import unittest

import numpy as np
import rtm_repair_memodaydory_axis as axis


class AxisTest(unittest.TestCase):
    def test_same_sign_motion_and_unobserved_coordinates(self):
        bits = np.zeros((1, 6, 2), bool)
        bits[:, 1] = True
        known = np.zeros_like(bits)
        known[:, :2] = True
        self.assertFalse(axis.possible(bits, known).any())
        known[:, 1, 1] = False
        self.assertTrue(axis.possible(bits, known).all())
        known[:] = False
        self.assertTrue(axis.possible(bits, known).all())

    def test_same_strength_and_mismatched_sign(self):
        bits = np.array(
            [
                [
                    [False, False],
                    [True, False],
                    [True, False],
                    [False, True],
                    [False, False],
                    [False, False],
                ]
            ]
        )
        known = np.ones_like(bits)
        order = axis.ranks()
        ok = axis.possible(bits, known)
        j = order.tolist().index([1, 0, 1])
        k = order.tolist().index([1, 1, 1])
        self.assertTrue(ok[0, j])
        self.assertFalse(ok[0, k])
        self.assertTrue(np.array_equal(ok, axis.possible(bits[..., ::-1], known)))
        bad = bits.copy()
        bad[:, 3] = bad[:, 2]
        self.assertFalse(axis.possible(bad, known).any())

    def test_incompatible_orders(self):
        # A turns positive only at the larger of the two gains.
        bits = np.zeros((2, 6, 2), bool)
        bits[0, 2, 0] = bits[1, 4, 0] = True
        info = axis.summary(axis.possible(bits, np.ones_like(bits)))
        self.assertEqual(info["localMisses"], 0)
        self.assertEqual(info["commonMisses"], 1)

    def test_shapes(self):
        bits = np.zeros((8, 6, 2), bool)
        for data in (bits[:0], bits[:, 1:], bits[..., 0], bits.astype(int)):
            with self.assertRaises(ValueError):
                axis.possible(data, data)
        with self.assertRaises(ValueError):
            axis.summary(np.ones((2, 2), bool))
