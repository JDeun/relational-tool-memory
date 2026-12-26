"""Synthetic checks for the union over two strengths."""

import unittest

import numpy as np
from rtm_repair_memodaystrengthcap_verify import grouped


class Strength(unittest.TestCase):
    def test_union_and_opposite(self):
        pred = np.zeros((2, 8, 9, 16, 16))
        pred[0, 0, 8, 3, 1] = 1
        boost = pred[:, :, ::4].copy()
        tick = np.full((3, 2, 2, 32), 8)
        tick[:, 1, 1] = 0
        truth = np.ones((3, 2, 32))
        truth[:, 1] = -1
        labels = np.zeros((16, 16, 2))
        labels[..., 0] = 1
        wins, losses = grouped(pred, boost, tick, truth, labels)
        np.testing.assert_array_equal(wins, [[6, 6], [0, 0]])
        np.testing.assert_array_equal(losses, [[6, 0], [0, 0]])
        boost[0, 0, 2, 3, 1] = 0
        boost[0, 4, 2, 3, 1] = 1
        wins, losses = grouped(pred, boost, tick, truth, labels)
        np.testing.assert_array_equal(wins, [[12, 6], [0, 0]])
        np.testing.assert_array_equal(wins, losses)
        tick[0, 0, 0, 0] = 5
        with self.assertRaises(ValueError):
            grouped(pred, boost, tick, truth, labels)
