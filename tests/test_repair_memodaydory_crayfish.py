import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_crayfish as f


class Crayfish(unittest.TestCase):
    def test_terminal_skew(self):
        value, sign = f.terminal((2, 1, 4, 5), 3, Q(2, 3))
        self.assertEqual(value, Q(13, 8))
        self.assertEqual(sign, -1)

    def test_leaf(self):
        self.assertEqual(list(f.leaves(-1)), [((), -1)])

    def test_receipt_order(self):
        tree = ((False, 1), (True, 1, -1))
        self.assertEqual(
            list(f.leaves(tree)),
            [(((1, None),), 1), (((-1, 1),), 1), (((-1, -1),), -1)],
        )

    def test_skip_keeps_next_available(self):
        child = ((False, -1), (False, 1))
        root = ((False, child), (False, 1))
        self.assertEqual(next(f.leaves(root)), (((1, None), (1, None)), -1))

    def test_invalid_plan(self):
        with self.assertRaises(ValueError):
            f.solve(3, Q(5, 7), "invalid")
