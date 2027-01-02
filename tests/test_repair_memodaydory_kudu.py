import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_kudu as k


class Probes(unittest.TestCase):
    def test_report(self):
        w = k.child(k.PRIOR, 0, "X", 1)
        self.assertEqual(w[-1], 25)
        second = k.child(w, 1, "Y", 1)
        self.assertEqual(second[-1], 16 * 43)
        opposite = k.child(w, 1, "Y", -1)
        self.assertEqual(opposite[-1], 16 * 7)
        self.assertEqual(
            tuple(a + b for a, b in zip(second, opposite, strict=True)),
            tuple(32 * x for x in w),
        )
        with self.assertRaises(ValueError):
            k.child(k.PRIOR, 0, "Y", 1)

    def test_branches(self):
        self.assertEqual(k.stop(k.PRIOR)[1], 0)
        self.assertEqual(k.stop((1,) + (0,) * 7)[1], -1)
        self.assertEqual(k.stop((0,) * 7 + (1,))[1], 1)
        self.assertEqual(k.stop((0,) * 5 + (1, 0, 1))[1], 0)

    def test_one_move(self):
        self.assertEqual(k.plan(1, "free", 1), (Q(3, 4), 0))
        self.assertEqual(k.plan(1, "fixed", 1, "X")[0], Q(3, 4) - Q(1, 2048))
        self.assertEqual(k.fixed(1, 1)[2], "")
        with self.assertRaises(ValueError):
            k.plan(1, "fixed", 2, "YY")

    def test_exchangeable(self):
        self.assertEqual(
            k.plan(4, "fixed", 3, "XXY")[0], k.plan(4, "fixed", 3, "XYX")[0]
        )

    def test_two(self):
        a = k.plan(0, "free", 2)[0]
        self.assertGreaterEqual(a, k.fixed(0, 2)[0])
