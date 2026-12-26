"""Small hand cases only. No execution of the MOONDIAL study."""

import unittest
from fractions import Fraction

import rtm_repair_memodaydory_moondial as mo
import rtm_repair_memodaydory_sundial as su


def node(a, b, branches=()):
    return [((0, 0, 0, value),) * 3 for value in (a, b)], branches


def toy_tree(root_stop, denied_bit):
    # A first check yields 2 + 2q. Both channels tie at each level.
    second = node(1, 0), node(0, 1)
    first = node(1 - denied_bit, denied_bit, (second, second))
    return node(root_stop, root_stop, ((first, first), (first, first)))


class MoondialTests(unittest.TestCase):
    def test_permission_value_and_ties(self):
        tree = toy_tree(3, 1)
        self.assertEqual(mo.policy(tree, (0, 1, 0), Fraction(1, 2)), "0")
        self.assertEqual(
            mo.policy(tree, (0, 1, 0), Fraction(3, 4)),
            "Z(permit(1,Z(0,1)),permit(1,Z(0,1)))",
        )

    def test_unreachable_decisions(self):
        for bit in (0, 1):
            tree = toy_tree(0, bit)
            self.assertEqual(mo.policy(tree, (0, 1, 0), 0), f"Z({bit},{bit})")
            self.assertEqual(mo.policy(tree, (0, 1, 0), 1), "Z(Z(0,1),Z(0,1))")
        self.assertEqual(mo.policy(toy_tree(4, 1), (0, 1, 0), 1), "0")

    def test_single_check_under_independent_polarity(self):
        for kind, expected in zip(su.KINDS, ("0", "Z(0,1)", "E(0,1)"), strict=True):
            self.assertEqual(mo.policy(su.tree(kind), (0, 1, 0), 0), expected)

    def test_histograms_and_legal_edits(self):
        bins = [{"masses": (1, 2, 3)}, {"masses": (3, 2, 1)}]
        tables = dict(mo.histories(2, bins))
        self.assertEqual(
            tables, {(2, 0): (1, 4, 9), (1, 1): (3, 4, 3), (0, 2): (9, 4, 1)}
        )
        self.assertCountEqual(
            mo.edits(tables),
            [
                ((2, 0), 0, 1, (1, 1)),
                ((1, 1), 0, 1, (0, 2)),
                ((1, 1), 1, 0, (2, 0)),
                ((0, 2), 1, 0, (1, 1)),
            ],
        )

    def test_conflict_and_query_refinement(self):
        plans = {
            (2, 0): {"a": "0", "b": "0", "c": "1"},
            (1, 1): {"a": "0", "b": "1", "c": "1"},
            (0, 2): {"a": "1", "b": "1", "c": "1"},
        }
        changes = list(mo.edits(plans))
        row = mo.summarize(plans, changes, ["a"])
        self.assertEqual((row["groups"], row["bits"]), (2, 1))
        self.assertEqual((row["edit_keys"], row["conflicting_keys"]), (3, 1))
        self.assertEqual(row["one_edit_codes_lower_bound"], 3)
        self.assertEqual(row["one_edit_bits_lower_bound"], 2)
        self.assertFalse(row["signature_updatable"])
        witness = row["example"]
        self.assertEqual((witness["old_bin"], witness["new_bin"]), (0, 1))
        self.assertEqual(witness["before"], {"a": "0"})
        self.assertEqual([case["after"] for case in witness["cases"]], ["0", "1"])
        for queries, groups, bits in [(["a", "b"], 3, 2), (["c"], 1, 0)]:
            row = mo.summarize(plans, changes, queries)
            self.assertEqual((row["groups"], row["bits"]), (groups, bits))
            self.assertEqual(row["one_edit_bits_lower_bound"], bits)
            self.assertTrue(row["signature_updatable"])
            self.assertIsNone(row["example"])
