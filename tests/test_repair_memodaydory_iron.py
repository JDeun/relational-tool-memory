import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_iron as i


class TestIron(unittest.TestCase):
    def test_tree_order(self):
        self.assertEqual(
            list(i.trees(1)),
            [((),), ((("R", 0),), (("R", 1),)), ((("F", 0),), (("F", 1),))],
        )
        self.assertEqual(len(set(i.trees(2))), 19)

    def test_copy(self):
        path = (("R", 1), ("F", 0), ("R", 1))
        self.assertEqual(i.controls(path, 0, True), 7 * 1 * 8)
        self.assertEqual(i.controls(path, 0, False), 7 * 1 * 7)
        self.assertEqual(i.controls(path[:-1] + (("R", 0),), 0, True), 0)

    def test_first_regular_after_fresh(self):
        path = (("F", 0), ("R", 1))
        self.assertEqual(i.controls(path, 1, True), 7 * 1 * 8)

    def test_root(self):
        # 001 is the unflipped pattern for parity zero.
        pair = i.masses((0, 0, 1), ())
        expected = 2 * (7 * 3 * 31 + 1) * 8**3
        self.assertEqual(pair, (expected, expected))

    def test_stop(self):
        panel = i.compile_panel((1, 0, 0), tuple(i.trees(1)))
        result = i.best(panel, Q(1, 4), Q(1, 8), Q(1))
        self.assertEqual(result["index"], 0)
        self.assertEqual(result["net"], Q(panel[2], i.TOTAL * 16))

    def test_missing_leaf(self):
        with self.assertRaises(ArithmeticError):
            i.compile_panel((0, 0, 0), [((),), ((("R", 1),),)])
