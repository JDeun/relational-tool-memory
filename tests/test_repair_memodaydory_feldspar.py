import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_feldspar as f


class Feldspar(unittest.TestCase):
    def test_price(self):
        self.assertEqual(f.cost(16, 256), Q(1, 4096))
        self.assertEqual(f.cost(16, 1), Q(1, 16))

    def test_one(self):
        self.assertEqual(
            f.distribution(1, Q(1, 4), "copied"),
            f.distribution(1, Q(1, 4), "independent"),
        )

    def test_repeat(self):
        self.assertEqual(
            f.distribution(4, 0, "copied"), [(0, Q(25, 32)), (4, Q(7, 32))]
        )

    def test_swapped(self):
        self.assertEqual(
            f.distribution(4, Q(3, 4), "reversed"),
            f.distribution(4, Q(1, 4), "independent"),
        )

    def test_unknown(self):
        with self.assertRaises(ValueError):
            f.distribution(2, 0, "unseen")

    def test_combine(self):
        z = f.combine(
            {"a": {"test": {"x": Q(1, 4)}}, "b": {"test": {"x": Q(1, 2)}}},
            [("a", Q(1, 3)), ("b", Q(2, 3))],
        )
        self.assertEqual(z["test"]["x"], Q(5, 12))
