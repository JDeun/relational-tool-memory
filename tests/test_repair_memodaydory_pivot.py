import unittest

import rtm_repair_memodaydory_pivot as p


class PivotTests(unittest.TestCase):
    def test_single_has_no_partner(self):
        tables = ((0, 1, 1, 1),)
        law = (1, 0, 2, 13)
        self.assertEqual(p.project(law, tables), 15)
        self.assertEqual(p.project(law, p.flip(tables, 0)), 2)
        self.assertEqual(p.restore(15, tables, 0, 13), 2)
        self.assertEqual(p.decisions(8), {"single": 0})
        self.assertEqual(p.decisions(9), {"single": 1})

    def test_single_ambiguous_at_tie(self):
        tables = ((0, 0, 1, 0),)
        changed = p.flip(tables, 0)
        x, y = (8, 0, 8, 0), (7, 0, 8, 1)
        self.assertEqual(p.project(x, tables), p.project(y, tables))
        self.assertEqual(p.project(x, changed), 8)
        self.assertEqual(p.project(y, changed), 9)
        self.assertEqual(p.restore(8, tables, 0, 1), 9)

    def test_joint_same_state_different_corrections(self):
        tables = ((0, 1, 1, 0), (0, 0, 1, 0))
        x, y = (12, 2, 2, 0), (0, 2, 2, 12)
        before = (12, 0, 2, 2)
        self.assertEqual(p.project(x, tables), before)
        self.assertEqual(p.project(y, tables), before)
        self.assertEqual(p.project(x, p.flip(tables, 1)), before)
        self.assertEqual(p.restore(before, tables, 1, 0), before)
        self.assertEqual(p.project(y, p.flip(tables, 1)), (0, 12, 2, 2))
        self.assertEqual(p.restore(before, tables, 1, 12), (0, 12, 2, 2))
        self.assertEqual(p.project(y, p.flip(tables, 0)), (0, 0, 14, 2))
        self.assertEqual(p.restore(before, tables, 0, 12), (0, 0, 14, 2))
        self.assertEqual(p.decisions(before), {"H": 0, "J": 0, "balanced": 0})
        self.assertEqual(p.decisions((0, 12, 2, 2)), {"H": 1, "J": 1, "balanced": 1})

    def test_reverse_from_11_in_second_layout(self):
        tables = ((0, 1, 1, 1), (0, 1, 0, 1))
        before = p.project((1, 3, 5, 7), tables)
        self.assertEqual(before, (1, 0, 5, 10))
        self.assertEqual(p.restore(before, tables, 0, 7), (1, 7, 5, 3))
        self.assertEqual(p.restore(before, tables, 1, 7), (1, 0, 12, 3))

    def test_priority_and_ties(self):
        # Balanced ties on 00, 01 and 10. H breaks that tie in favor of 00.
        self.assertEqual(p.decisions((4, 6, 6, 0)), {"H": 0, "J": 1, "balanced": 0})
        self.assertEqual(p.decisions((2, 6, 6, 2)), {"H": 1, "J": 1, "balanced": 1})
        self.assertEqual(p.decisions((7, 7, 0, 2))["J"], 1)
        self.assertEqual(p.decisions((4, 4, 4, 4)), {"H": 0, "J": 0, "balanced": 0})
