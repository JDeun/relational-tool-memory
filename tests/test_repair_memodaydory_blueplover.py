import unittest

import rtm_repair_memodaydory_blueplover as t


class Tap(unittest.TestCase):
    def test_ratios(self):
        for i, r in enumerate((t.Q(2, 3), t.Q(3, 2))):
            a, b, c = t.moments(t.distribution(i, t.pure(1), t.Q(1, 2)))
            self.assertEqual(b / a, r)
            self.assertEqual(c, 0)
        self.assertEqual(t.study()["mass"], "1")
