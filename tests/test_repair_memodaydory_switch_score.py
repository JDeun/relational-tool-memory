"""Check complete conflicting pairs, selection thresholds and harm accounting."""

import unittest

import numpy as np
from rtm_repair_memodaydory_switch import evaluate


class SwitchGate(unittest.TestCase):
    def test_conditions(self):
        y = np.tile([True, False, False, False], 16)
        base = np.where(y, 1.0, -1.0)
        previous = np.broadcast_to(-base, (3, 2, 3, 64)).copy()
        scores = previous.copy()
        scores[2, 1, 0] = base

        def grade():
            return evaluate(
                {"scores": scores, "scale": np.ones_like(scores)},
                y,
                base,
                {"scores": previous},
            )

        good = grade()
        self.assertTrue(good["primary"])
        self.assertEqual(good["compared"]["harmed"][2][1], [0, 64, 64])
        self.assertEqual(good["compared"]["bothConflict"][2][1], [16, 0, 0])
        scores[2, 1, 2, ::4] = base[::4]
        self.assertTrue(grade()["primary"])
        scores[2, 1, 2, 1::4] = base[1::4]
        self.assertFalse(grade()["gates"]["aboveNegated"])
        scores[2, 1, 2] = -base
        scores[0, 1, 0] = base
        self.assertFalse(grade()["gates"]["allDirect"])
