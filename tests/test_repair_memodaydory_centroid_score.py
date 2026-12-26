"""Check type-specific gates, sorting and the direction of paired changes."""

import unittest

import numpy as np
from rtm_repair_memodaydory_centroid import evaluate


class Counts(unittest.TestCase):
    def test_gate(self):
        layout = np.random.default_rng(36252).permutation(32).reshape(8, 4)
        order = (layout.ravel()[:, None] * 2 + np.arange(2)).ravel()
        y = np.tile([True, False, True, False, False, False, False, False], 8)
        s = np.broadcast_to(np.where(y, 1.0, -1.0), (3, 3, 64)).copy()
        s[2, 1, [1, 2]] *= -1
        s[2, 2, [1, 6, 14, 17]] *= -1

        def calc():
            return evaluate(
                {"scores": s[..., order]}, y[order], layout, -s[0, 0, order]
            )

        a = calc()
        self.assertTrue(a["primary"])
        self.assertEqual(a["corrected"][2], [64, 62, 60])
        self.assertEqual(a["harmed"][2], [0, 0, 0])
        self.assertEqual(a["languages"][2][1], [31, 31])
        self.assertEqual(a["byType"][2][2], [30, 30])
        self.assertEqual(a["situationAdvantage"][2][0], [2, 0, 0, 0, 0, 0, 0, 0])
        s[2, 0, 4] *= -1
        s[2, 1, 3] *= -1
        self.assertFalse(calc()["primary"])
