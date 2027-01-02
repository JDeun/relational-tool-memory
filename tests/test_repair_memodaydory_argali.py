import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_argali as a


class Beliefs(unittest.TestCase):
    def test_weak(self):
        self.assertEqual(a.law((16, 0, "weak"), (-1, 1)), Q(1, 4))
        self.assertEqual(a.law((-16, 16, "weak"), (-1, -1)), 1)

    def test_copy(self):
        fresh = 1 - a.H
        self.assertEqual(a.law((16, 0, "case"), (-1, 1, 1)), fresh / 8)
        self.assertEqual(a.law((16, 0, "request"), (-1, 1, 1)), fresh**2 / 8)

    def test_conditional(self):
        w = a.update(a.PRIOR, (), -1)
        lo, hi = (a.update(w, (-1,), x) for x in (-1, 1))
        self.assertEqual(
            tuple(x + y for x, y in zip(lo, hi)), tuple(x * a.BASE for x in w)
        )
        with self.assertRaises(ArithmeticError):
            a.update(a.PRIOR, (-1,), 1)

    def test_stop(self):
        self.assertEqual(a.plan(1, 0, 0), {"net": "3/4", "tree": 0})
        self.assertEqual(a.terminal((0, 1, 0, 0, 0, 0)), (29 * 64, -1))
        self.assertEqual(a.terminal((0, 0, 0, 0, 0, 1)), (29 * 64, 1))
