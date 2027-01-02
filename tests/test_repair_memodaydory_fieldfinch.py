import unittest

import rtm_repair_memodaydory_fieldfinch as t


class Dual(unittest.TestCase):
    def test_duality(self):
        r = t.vec("write")
        s = (2, 3, 5, 7)
        for e in ((1, "C", 1), (-1, "V", 1), (-1, "N", 0)):

            def dot(a, b):
                return sum(i * j for i, j in zip(a, b, strict=True))

            self.assertEqual(dot(r, t.m.step(s, *e)), dot(t.dual(r, e), s))
