import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_catfish as c


class OneCorrection(unittest.TestCase):
    def test_ties(self):
        self.assertEqual(c.decide(Q(3, 4)), 0)
        self.assertEqual(c.decide(Q(1, 4)), 0)

    def test_width(self):
        self.assertEqual([c.bits(k) for k in (1, 2, 3, 4, 5)], [0, 1, 2, 2, 3])

    def test_no_shared_edit(self):
        self.assertFalse(c.conflict(((1, -1), (0, -1, 1)), ((-1, 1), (0, 1, -1))))

    def test_shared_edit(self):
        self.assertTrue(
            c.conflict(
                ((1, 1, 1, 1), (1, 1, 1, 1, 1)), ((1, 1, 1, -1), (1, 0, 0, 0, 1))
            )
        )

    def test_balanced(self):
        xs = (1, -1, 1, -1)
        self.assertEqual(c.posterior(xs), Q(1, 2))
        self.assertEqual(c.posterior(c.flip(xs, 1)), Q(9, 10))
        self.assertEqual(c.flip(c.flip(xs, 1), 1), xs)

    def test_margin(self):
        self.assertEqual(c.supplied_read(8, 2, 1, False), 1)
        self.assertEqual(c.supplied_read(8, 1, 1, False), 0)
        self.assertEqual(c.supplied_read(8, 0, 1, False), -1)

    def test_bad_support(self):
        with self.assertRaises(ValueError):
            c.supplied_read(4, 4, -1, True)
        with self.assertRaises(ValueError):
            c.theory(3)
        with self.assertRaises(ValueError):
            c.bits(0)
