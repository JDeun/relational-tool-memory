"""Small deterministic checks for cross-moment separation."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_wallcreeper as w


class TestWallcreeper(unittest.TestCase):
    def test_signed_command(self):
        u, v, _ = w.COORDINATE
        self.assertEqual(w.command(u, v, 1, 1, 1, -1), (Q(5, 4), -Q(7, 4), 0))
        self.assertEqual(w.command(u, v, -1, 1, 1, 0), (-Q(5, 4), 0, 0))

    def test_normalization_on_one_entry(self):
        # ad=35/16. An entry contributed only by C=-1 at probability 1/4.
        m1, m2 = ((-Q(35, 64),),), ((Q(35, 64),),)
        self.assertEqual(w.separate(m1, m2, -1, Q(1, 4)), ((1,),))
        self.assertIsNone(w.separate(m1, m2, 1, Q(0)))

    def test_repeated_eigenvalue(self):
        m = ((0, 0, 3), (0, 0, 0), (3, 0, 0))
        self.assertEqual(w.spectrum(w.square(m), w.COORDINATE), ([9, 0, 9], 2))
