"""Hand-built output tables for the subset enumeration."""

import unittest
from types import SimpleNamespace

import rtm_repair_memodaydory_pipit as p


class PipitTests(unittest.TestCase):
    def test_only_selected_answers(self):
        answers = {"stop": "+-", "V-": "--", "V+": "++", "D-": None}
        self.assertEqual(
            p.signature(SimpleNamespace(action="stop", answers=answers)), ("stop", "+-")
        )
        self.assertEqual(
            p.signature(SimpleNamespace(action="V", answers=answers)), ("V", "--", "++")
        )

    def test_low_bit_is_link(self):
        self.assertEqual(p.GROUPS["L"], (1,))
        self.assertEqual(p.GROUPS["ABCSUL"], (32, 16, 8, 4, 2, 1))
        outputs = ["a", "b", "a", "a"]
        self.assertEqual(p.partition(outputs, ())["classes"], [0, 1, 0, 0])
        linked = p.partition(outputs, (1,))
        self.assertEqual(linked["classes"], [0, 1, 2, 2])
        self.assertEqual(linked["counts"], [2, 3])
        self.assertEqual(linked["bits"], 2)

    def test_two_edits_needed(self):
        out = p.partition([1] + [0] * 7, (4, 2, 1))
        self.assertEqual(out["counts"], [2, 5, 8])
        self.assertEqual(out["depth"], 2)
        self.assertEqual(out["classes"], list(range(8)))

    def test_constant(self):
        out = p.partition([0, 0, 0, 0], (2, 1))
        self.assertEqual(out["counts"], [1])
        self.assertEqual((out["depth"], out["bits"]), (0, 0))
