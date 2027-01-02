import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_yew as y

IDENTITY = y.maple.Hardware(tuple(range(7)), (1,) * 7)


class Yew(unittest.TestCase):
    def test_calibration(self):
        p, w = y.calibration(IDENTITY, 3, F(1, 8))
        self.assertEqual(p, F(11, 64))
        self.assertEqual(F(sum(k * v for k, v in enumerate(w)), sum(w)), 15 * p)
        self.assertEqual(y.calibration(IDENTITY, 2, F(1, 8))[0], F(1, 2))
        flipped = IDENTITY._replace(signs=(1,) * 6 + (-1,))
        self.assertEqual(y.calibration(flipped, 3, F(1, 8))[0], 1 - p)

    def test_leaf(self):
        self.assertEqual(list(y.leaves("3......", ())), [(3, 0, 1024)])
        self.assertEqual(
            list(y.leaves("401....", (13,))), [(0, 1, 19 * 32), (1, 1, 13 * 32)]
        )
        self.assertEqual(
            list(y.leaves("405..23", (13, 5))),
            [(0, 1, 19 * 32), (2, 2, 13 * 27), (3, 2, 13 * 5)],
        )

    def test_errors(self):
        with self.assertRaises(ValueError):
            list(y.leaves("44.....", (10,)))
        with self.assertRaises(ValueError):
            list(y.leaves("4......", (10,)))
        with self.assertRaises(ValueError):
            list(y.leaves("45.6...", (10, 11, 12)))

    def test_constant(self):
        values = y.evaluate(y.condition(IDENTITY, -1), [["0......"] * 8] * 16)
        z = y.metrics(y.expectation(values, [1] * 16))
        self.assertEqual((z["hit"], z["joint"], z["calls"]), (F(1, 2), F(1, 4), 0))

    def test_two_independent(self):
        values = y.evaluate(y.condition(IDENTITY, 1), [["4550123"] * 8] * 16)
        z = y.metrics(y.expectation(values, [1] * 16))
        x, yhit = F(26, 32), F(27, 32)
        self.assertEqual(z["qhit"], [x, yhit, x * yhit + (1 - x) * (1 - yhit)])
        self.assertEqual(z["net"], x * yhit - F(2, 64))

    def test_first_bit(self):
        table = [["0......"] * 4 + ["2......"] * 4] * 16
        lo, hi = (
            y.metrics(
                y.expectation(y.evaluate(y.condition(IDENTITY, r), table), [1] * 16)
            )
            for r in (-1, 1)
        )
        self.assertEqual(lo["qhit"][0], F(27 * 3 + 5 * 13, 32 * 16))
        self.assertEqual(hi["qhit"][0], F(27, 32))
