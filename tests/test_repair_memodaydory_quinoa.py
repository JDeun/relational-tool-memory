import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_quinoa as q


class Transfer(unittest.TestCase):
    def test_shift(self):
        law = (0, Q(1, 2), 1)
        self.assertEqual(q.match(3, law, "matched_source"), Q(5, 8))
        self.assertEqual(q.match(3, law, "reversed_source"), Q(1, 2))
        self.assertEqual(q.match(3, law, "residual"), Q(33, 64))

    def test_fresh(self):
        for mode in q.SHIFTS[:2]:
            self.assertEqual(q.match(2, (1, 0, 1), mode), Q(5, 8))
        with self.assertRaises(ValueError):
            q.match(-1, (1, 2, 0), "residual")
