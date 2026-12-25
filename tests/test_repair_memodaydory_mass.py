"""Small independent grid and corruption checks."""

import unittest

from rtm_repair_memodaydory_mass import codes, seal
from rtm_repair_memodaydory_mass_audit import audit, feasible


class Counts(unittest.TestCase):
    def test_partitions(self):
        self.assertEqual(len(list(codes(5))), 15)
        self.assertEqual(len(list(codes(4))), 5)

    def test_graph(self):
        triangle = ((0, 1), (0, 2), (1, 2))
        self.assertFalse(feasible(4, triangle, 2))
        self.assertTrue(feasible(4, triangle, 3))

    def test_tiny(self):
        for n in (2, 3, 4, 5):
            out = audit(seal(n))
            self.assertEqual(out["minimum"]["probabilities"]["colors"], n - 1)
            self.assertEqual(out["scores"]["count"]["worlds"], n * (2**n - 2) * 2**n)

    def test_wrong(self):
        d = seal(4)
        d["minimal"]["probabilities"] = [0, 0, 0]
        with self.assertRaises(ValueError):
            audit(d)
        d = seal(3)
        d["tables"][0][-1] += 1
        with self.assertRaises(ValueError):
            audit(d)
