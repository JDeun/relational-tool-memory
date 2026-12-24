import unittest

import numpy as np
from rtm_repair_memodaybinarycap_verify import enumerate_pairs, open_signs, ticks


class BinaryCapAudit(unittest.TestCase):
    def test_neutral_and_flat_fall_back_to_x(self):
        scores = np.zeros((10, 9, 16, 16))
        scores[2] = scores[7] = 1
        scores[6] = -5
        scores[6, 1] = -6
        scores[6, 8] = -4
        scores[7, 8] = 0
        internal, direct = open_signs(scores)
        self.assertTrue(direct[4].all() and direct[0].all() and direct[8].all())
        self.assertFalse(direct[1].any() or internal[8].any())

    def test_opposite_past_and_round_even(self):
        old = np.ones((1, 32), int)
        old[:, 1::2] = -1
        prob = np.zeros((1, 2, 2, 32))
        prob[:, 1] = 1
        prob[:, 0, 1] = 3 / 16
        t = ticks(old, prob)
        np.testing.assert_array_equal(t[0, 0, :, :2], [[8, 0], [6, 2]])
        np.testing.assert_array_equal(t[0, 1, 0, :2], [0, 8])
        prob[0, 0, 0, 1] = np.nan
        with self.assertRaises(ValueError):
            ticks(old, prob)

    def test_direction_and_twins(self):
        routes = np.zeros((2, 9, 16, 16), bool)
        routes[0, 0, 0, :3] = True
        routes[1, 8, 0, :2] = True
        facts = np.zeros((16, 16, 2), int)
        facts[..., 0] = 1
        truth = np.ones((2, 2, 32), int)
        truth[0, 1] = -1
        tick = np.zeros((2, 2, 2, 32), int)
        tick[:, 1] = 8
        # Two sites for context zero, three positive and one negative true directions.
        np.testing.assert_array_equal(
            enumerate_pairs(routes, facts, truth, tick), [[18, 4], [6, 12]]
        )
        tick[0, 1, 0, 0] = -1
        with self.assertRaises(ValueError):
            enumerate_pairs(routes, facts, truth, tick)

    def test_no_divergence(self):
        routes = np.ones((2, 9, 16, 16), bool)
        result = enumerate_pairs(
            routes,
            np.zeros((16, 16, 2)),
            np.ones((1, 2, 32)),
            np.ones((1, 2, 2, 32), int),
        )
        self.assertFalse(result.any())
