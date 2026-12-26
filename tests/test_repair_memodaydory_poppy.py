import unittest

import rtm_repair_memodaydory_poppy as p


class TestPoppy(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(p.simplex((1, -1, -1)), (1, -1, -1))
        self.assertEqual(p.simplex((2, 2, 2)), (1, 1, 1))

    def test_cross(self):
        self.assertEqual(p.terms(1, "0"), (-2, 2, -4))
        self.assertEqual(p.terms(3, "3"), (-2, -2, 4))

    def test_all_positive(self):
        out = p.fit("3" * 16, [0] * 9 + [1] * 3 + [2] * 3 + [3], 1)
        self.assertEqual(out["joint"], (1, 1, 1))
        self.assertEqual(out["high"], (1, 1, 1))
        with self.assertRaises(ValueError):
            p.fit("1" * 15, [0] * 16, 1)
