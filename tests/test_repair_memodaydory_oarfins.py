import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_oarfins as f


class Corrections(unittest.TestCase):
    def test_empty(self):
        self.assertIsNone(f.first_x(((), (), ())))
        with self.assertRaises(ValueError):
            f.toggle(((),), 0)

    def test_earliest_observed(self):
        log = ((), (-1, 1), (1,))
        self.assertEqual(f.first_x(log), 1)
        self.assertEqual(f.toggle(log, 1), ((), (1, 1), (1,)))
        self.assertEqual(f.toggle(f.toggle(log, 1), 1), log)

    def test_subset(self):
        self.assertEqual(f.available((-1, 1), 1), (-1,))
        self.assertEqual(f.available((-1,), 0), ())
        self.assertIsNone(f.available((-1,), 2))
        self.assertIsNone(f.available((), 1))

    def test_posterior_scaling(self):
        a = f.normalized((3, 0, 2))
        b = f.normalized((9, 0, 6))
        self.assertEqual(f.variation(a, b), 0)
        self.assertEqual(f.variation(a, (0, 0, 1)), Q(3, 5))
