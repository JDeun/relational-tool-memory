import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_pollux as p


class Examples(unittest.TestCase):
    def test_distinct_pairings(self):
        self.assertEqual(list(p.layouts((8, 4, 2, 1), 2)), [(12, 3), (10, 5), (9, 6)])

    def test_invalid_width(self):
        with self.assertRaises(ValueError):
            list(p.layouts((4, 2, 1), 2))

    def test_reversible(self):
        for width in (1, 2):
            report = p.compare([0, 1, 1, 0], [1, 3, 1, 7], width)["optimal"]
            self.assertEqual(report["expected_blocks"], 0)
            self.assertEqual(report["decision_nodes"], 0)
            self.assertEqual(report["verified"], 8)

    def test_full_record(self):
        # OR. The stored 00 identifies the target without any reads.
        # For the two edit positions this happens at true 10 and 01.
        result = p.compare([0, 1, 1, 1], [10, 2, 1, 1], 2)["optimal"]
        self.assertEqual(result["expected_blocks"], Q(25, 28))
        self.assertEqual(result["expected_bits"], Q(25, 14))
        self.assertEqual(result["worst_blocks"], 1)
        self.assertEqual(result["unweighted_total_bits"], 12)
        self.assertEqual(result["decision_nodes"], 2)

    def test_single_bit(self):
        labels = [0, 1, 1, 1]
        weights = [10, 2, 1, 1]
        report = p.compare(labels, weights, 1)
        reference = p.r.evaluate(labels, weights, "optimal")
        self.assertEqual(report["contiguous"], report["optimal"])
        self.assertEqual(
            report["optimal"]["expected_blocks"], reference["expected_reads"]
        )

    def test_adaptive(self):
        # Select bit 1 or 2 using bit 0, so two singleton reads suffice.
        targets = [0, 0, 0, 1, 1, 0, 1, 1]
        layout = (4, 2, 1)
        best, smallest, clear = p.planner(
            targets, [1] * 8, layout, p.make_splits(8, layout)
        )
        self.assertEqual(best(255), (16, 2))
        tree = smallest(255, 2)
        self.assertEqual(tree.nodes, 3)
        self.assertEqual(tree.mask, 1)
        self.assertEqual([p.lookup(tree, x)[0] for x in range(8)], targets)
        clear()
