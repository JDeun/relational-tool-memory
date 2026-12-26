import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_rigel as r


class HandExamples(unittest.TestCase):
    def test_weighted_and(self):
        data = ([0] * 4, [0, 0, 0, 1], [1, 1, 8, 1])
        plan = r.forest(*data, "optimal")[0]
        self.assertEqual(plan.cost, 13)
        self.assertEqual(plan.flag, 1)
        self.assertEqual(plan.lookup(2), (0, 1))
        self.assertEqual(plan.lookup(3), (1, 2))
        self.assertEqual(r.forest(*data, "oldest")[0].cost, 20)

    def test_fixed_position_is_free(self):
        for order in r.ORDERS:
            plan = r.forest([0, 0, 1, 1], [0, 1, 1, 0], [1] * 4, order)
            self.assertEqual([root.worst for root in plan.values()], [1, 1])
            self.assertEqual(plan[1].lookup(2), (1, 1))

    def test_reversible_parity(self):
        out = r.evaluate([0, 1, 1, 0], [2, 3, 5, 7], "optimal")
        self.assertEqual(out["expected_reads"], 0)
        self.assertEqual(out["decision_nodes"], 0)
        self.assertEqual(out["no_reads"], 1)
        self.assertEqual(out["verified"], 8)

    def test_corrected_law(self):
        # OR partition. For a flip at the oldest position, true word 10
        # maps to stored 00 (no read), and all other cases need only the newest bit.
        out = r.evaluate([0, 1, 1, 1], [10, 2, 1, 1], "optimal")
        self.assertEqual(out["by_position"], [Q(13, 14), Q(12, 14)])
        self.assertEqual(out["expected_reads"], Q(25, 28))
        self.assertEqual(out["no_reads"], Q(3, 28))
        self.assertEqual(out["worst_reads"], 1)
        self.assertEqual(out["decision_nodes"], 2)

    def test_tie_prefers_oldest(self):
        root = r.forest([0] * 4, [0, 1, 1, 0], [1] * 4, "optimal")[0]
        self.assertEqual((root.cost, root.worst, root.nodes, root.flag), (8, 2, 3, 2))

    def test_invalid_support(self):
        with self.assertRaises(ValueError):
            r.forest([0] * 3, [1] * 3, [1] * 3, "newest")
