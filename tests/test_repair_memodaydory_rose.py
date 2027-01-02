import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_rose as r


class TestRose(unittest.TestCase):
    def test_equal_mixture(self):
        self.assertEqual(r.correlations({(1, -1, 1, 1): Q(1)}, Q(1, 2)), (0,) * 4)

    def test_constant(self):
        d = r.risk((Q(1),) * 4, 1, 16, True)
        self.assertEqual(d["mse"], 0)
        self.assertEqual(d["n"], (9, 3, 3, 1))

    def test_bad_budget(self):
        with self.assertRaises(ValueError):
            r.risk((Q(1),) * 4, 1, 15, False)
