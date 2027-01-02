import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_saiga as s


class ObservableSigns(unittest.TestCase):
    def test_two_fair_reports(self):
        for law in ("per_event", "per_request"):
            row = s.distribution(2, Q(-1, 2), 0, Q(1, 2), law)
            self.assertEqual(row["probabilities"], (Q(3, 8), Q(1, 8), Q(1, 8), Q(3, 8)))
            self.assertEqual(row["moments"]["X"], 0)
            self.assertEqual(row["moments"]["XY"], Q(1, 2))

    def test_three_fair_reports(self):
        args = (Q(1, 3), 0, Q(1, 2))
        self.assertEqual(s.moment(*args, "per_request", 0, 2), Q(1, 4))
        self.assertEqual(s.moment(*args, "per_event", 0, 2), Q(1, 2))
        self.assertEqual(s.moment(*args, "per_request", 1, 1), Q(1, 2))

    def test_odd_and_even(self):
        args = (Q(-1, 2), Q(1, 2), Q(1, 2), "per_event")
        self.assertEqual(s.moment(*args, 1, 2), Q(-5, 32))
        self.assertEqual(s.moment(*args, 1, 3), Q(17, 32))
        self.assertEqual(s.moment(*args, 0, 0), 1)

    def test_perfect_reference(self):
        law = s.distribution(3, Q(-1, 2), 1, 0, "weak")
        self.assertEqual(law["probabilities"], (Q(3, 4), 0, 0, 0, 0, 0, 0, Q(1, 4)))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            s.distribution(0, 1, 1, 1, "weak")
        with self.assertRaises(ValueError):
            s.moment(0, 1, 2, "per_request", 1, 1)
        with self.assertRaises(ValueError):
            s.moment(0, 1, 1, "other", 1, 1)
