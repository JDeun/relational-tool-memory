import unittest
from fractions import Fraction

from rtm_repair_memodaydory_pecan import likelihood, settings_for, summarize


class PecanTests(unittest.TestCase):
    def test_reversed_line_changes_only_transmitted_noise(self):
        setting = (1, -1, 1, -1)
        self.assertEqual(likelihood("000", setting), Fraction(27, 32))
        self.assertEqual(likelihood("001", setting), Fraction(15, 32))
        self.assertEqual(likelihood("111", setting), Fraction(19, 32))

    def test_ordinary_line_and_equal_roles(self):
        ordinary = (-1, 1, -1, 1)
        self.assertIn(ordinary, settings_for("passive"))
        self.assertNotIn((-1, 1, -1, -1), settings_for("passive"))
        self.assertEqual(likelihood("010", ordinary), likelihood("011", ordinary))
        equal = (-1, -1, 1, -1)
        self.assertIn(equal, settings_for("x_equals_y"))
        self.assertNotIn(ordinary, settings_for("x_equals_y"))
        self.assertEqual(likelihood("001", equal), likelihood("101", equal))

    def test_uncontrolled_error_marginalizes_before_comparison(self):
        setting = (1, -1, -1)
        self.assertIn(setting, settings_for("uncontrolled_e"))
        self.assertEqual(likelihood("001", setting), Fraction(9, 16))

    def test_minimal_design_with_duplicate_row_and_hidden_pair(self):
        def row(values):
            return {h: Fraction(v, 8) for h, v in zip("abcde", values, strict=True)}

        first = row([1, 2, 1, 5, 5])
        second = row([1, 3, 5, 3, 3])
        report = summarize({(1,): second, (-1,): first, (0,): second})
        self.assertEqual(report["groups"], [["a"], ["b"], ["c"], ["d", "e"]])
        self.assertEqual(report["inseparable_pairs"], 1)
        self.assertEqual(report["separable_pairs"], 9)
        self.assertEqual(report["minimum_size"], 2)
        self.assertEqual(report["minimum_design_count"], 2)
        self.assertEqual(report["design"], [(-1,), (0,)])
        self.assertEqual(report["min_nonzero_gap"], "1/8")
        self.assertEqual(report["min_pair_linf_gap"], "1/4")

    def test_identical_laws_need_no_experiment(self):
        report = summarize({(1,): {"a": Fraction(1, 2), "b": Fraction(1, 2)}})
        self.assertEqual(report["class_count"], 1)
        self.assertEqual(report["design"], [])
        self.assertEqual(report["minimum_design_count"], 1)
        self.assertIsNone(report["min_nonzero_gap"])
        self.assertIsNone(report["min_pair_linf_gap"])
