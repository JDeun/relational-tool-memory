import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_sulfur as s


class Sulfur(unittest.TestCase):
    def test_order(self):
        cases = s.histories()
        self.assertEqual(cases, tuple(sorted(set(cases))))
        self.assertEqual(len(cases), 24)
        self.assertEqual(cases[16], (1, -1, -1, -1, -1))

    def test_copy(self):
        self.assertEqual(
            s.posterior((1, 1, 1, 1, 1), Q(1, 2), Q(1, 4)),
            (Q(11, 128), Q(10, 11), Q(1, 2), Q(8, 11)),
        )

    def test_two_independent(self):
        self.assertEqual(
            s.posterior((0, 1, 1, 1, 1), Q(1, 2), Q(1, 4)),
            (Q(55, 1024), Q(10, 11), Q(4, 5), Q(19, 22)),
        )

    def test_no_intervention(self):
        posterior = s.infer((0, 1, -1, -1, -1), Q(3, 4), Q(1, 8), "early")
        self.assertEqual(posterior[3], Q(3, 4))
        self.assertEqual(posterior[2], posterior[1] / 2)

    def test_tied_sign(self):
        self.assertEqual(s.sign(0), 1)

    def test_impossible_copy(self):
        with self.assertRaises(ValueError):
            s.posterior((1, 1, 1, -1, 1), Q(1, 2), Q(1, 4))
