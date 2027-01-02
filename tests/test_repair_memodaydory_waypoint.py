import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_waypoint as w


class WaypointTest(unittest.TestCase):
    def test_binary_rates(self):
        rates = (Q(0), Q(1, 2))
        self.assertEqual(w.calibration(0, 0, rates), (Q(1, 4), [1, 1]))
        self.assertEqual(w.calibration(1, 0, rates), (Q(1, 6), [1, Q(1, 2)]))
        self.assertEqual(w.calibration(1, 1, rates), (Q(1, 2), [0, Q(1, 2)]))

    def test_count(self):
        self.assertEqual(w.calibration(3, 1, (Q(1, 2),)), (Q(1, 2), [Q(3, 8)]))

    def test_delivery(self):
        sample = ((1, -1), (1, 1))
        freeze = w.endpoints([sample], 2)
        self.assertEqual(freeze(w.HALF), freeze(None))
        self.assertEqual(
            w.realize(freeze(Q(0)), Q(1, 4)),
            {"net": Q(3, 4) - Q(2, 128), "verification": 1},
        )
        self.assertEqual(
            w.realize(freeze(None), Q(1, 4)), {"net": Q(1, 2), "verification": 0}
        )

    def test_calibration_value(self):
        freeze = w.endpoints([((1, -1), (1, 1))], 2)
        rates = (Q(0), Q(1, 2))
        self.assertEqual(w.evaluate(freeze, 0, rates)["gain"], 0)
        row = w.evaluate(freeze, 1, rates)
        self.assertEqual(row["gain"], Q(1, 256))
        self.assertEqual(row["average"]["posterior"]["verification"], Q(3, 4))
