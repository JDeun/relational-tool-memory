import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_bobcat as b


class Oriented(unittest.TestCase):
    def test_calibration(self):
        self.assertEqual(b.calibration(0), {0: 1})
        self.assertEqual(b.calibration(3), {1: Q(9, 16), 3: Q(7, 16)})
        with self.assertRaises(ValueError):
            b.calibration(2)

    def test_shared_orientation(self):
        self.assertEqual(b.factors(0, 1, 0), (16, 16))
        self.assertEqual(b.factors(0, 2, 0), (200, 200))
        self.assertEqual(b.factors(1, 1, 0), (44, 20))
        for d in (0, 1, 3):
            left, right = b.factors(d, 2, 1), b.factors(d, 1, 2)
            self.assertEqual(
                [a + c for a, c in zip(left, right, strict=True)],
                [16 * x for x in b.factors(d, 1, 1)],
            )

    def test_one_read(self):
        self.assertEqual(b.solve(Q(0), 2, True, 1, 1).tree[0], 0)
        self.assertEqual(b.solve(Q(1), 2, True, 1, 1).tree[0], 3)

    def test_known_wiring(self):
        for t in (Q(0), Q(1)):
            self.assertEqual(
                b.solve(t, 2, True, 3, 2).value(t), b.solve(t, 2, False, 0, 2).value(t)
            )
