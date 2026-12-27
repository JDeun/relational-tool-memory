"""Small checks of symmetric moments, count factors and paired decisions."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_prinia as p


class Moments(unittest.TestCase):
    def test_two_observations_with_shared_second_moment(self):
        for law in (p.FIXED, p.SPREAD):
            self.assertEqual(p.direct(law, 2, 1), (Q(3, 8), Q(0)))
            self.assertEqual(p.direct(law, 2, 2), (Q(5, 16), Q(2, 5)))
            self.assertEqual(
                p.polynomial(p.moments(law, 2), p.terms(2, 1), 1), (Q(3, 8), Q(0))
            )

    def test_three_errors(self):
        coeff = p.terms(3, 0)
        self.assertEqual(coeff, (1, -3, 3, -1))
        for law, t in ((p.FIXED, -Q(13, 28)), (p.SPREAD, -Q(57, 112))):
            self.assertEqual(p.direct(law, 3, 0), (Q(7, 32), t))
            self.assertEqual(p.polynomial(p.moments(law, 4), coeff, 0), (Q(7, 32), t))

    def test_support_recursion(self):
        m = p.reconstruct(Q(1), Q(1, 4), Q(13, 128), 8)
        self.assertEqual(m, p.moments(p.MIXED, 8))
        self.assertEqual(m[6], Q(97, 2048))

    def test_purchase_and_answer_by_truth(self):
        q = Q(9, 32)
        fixed, spread = -Q(13, 28), -Q(57, 112)
        a = p.plan(q, fixed)
        b = p.plan(q, spread)
        self.assertEqual(a, (False, (0, 0)))
        self.assertEqual(b, (True, (1, 0)))
        self.assertEqual(p.compare(q, fixed, a, b)["loss"], Q(1, 448))
        self.assertEqual(p.compare(q, spread, b, a)["loss"], Q(9, 448))

    def test_ties(self):
        self.assertEqual(p.plan(Q(1, 2), Q(1, 32)), (False, (0, 0)))
        self.assertEqual(p.plan(Q(3, 4), Q(0)), (False, (1, 1)))


if __name__ == "__main__":
    unittest.main()
