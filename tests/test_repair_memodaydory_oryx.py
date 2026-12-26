import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_oryx as o


class Challenge(unittest.TestCase):
    def test_never_copy(self):
        s = (7, 2, 0)
        self.assertEqual(o.joint(s, 1, -1, "Y"), o.joint(s, 1, -1, "Z"))
        self.assertEqual(o.joint(s, 1, -1, "Y"), 240)

    def test_copy(self):
        s = (-2, 7, 4)
        self.assertEqual(o.joint(s, -1, 1, "Y"), 0)
        self.assertEqual(o.joint(s, -1, 1, "Z"), 8 * (64 + 14))

    def test_integrates(self):
        w = o.update((1,) * 8, 0, "X", -1)
        for arm in "YZ":
            a, b = (o.update(w, -1, arm, y) for y in (-1, 1))
            self.assertEqual(
                tuple(x + y for x, y in zip(a, b, strict=True)),
                tuple(x * 128 for x in w),
            )
        with self.assertRaises(ValueError):
            o.update(w, 0, "Y", 1)

    def test_no_signal(self):
        for n in (0, 1):
            self.assertEqual(Q(o.solve("free", 1, n)["net"]), Q(11, 16))

    def test_relaxation(self):
        x = [Q(o.solve(m, 1, 3)["net"]) for m in o.ALLOWED]
        self.assertGreaterEqual(x[-1], max(x))
        self.assertLessEqual(x[0], min(x))
