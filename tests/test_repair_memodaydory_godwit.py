import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_godwit as g


class PathLaw(unittest.TestCase):
    def test_restricted_uniform(self):
        p = (Q(1, 3), Q(2, 3))
        self.assertEqual(g.draw(p, Q(1, 3)), (1, 0))
        self.assertEqual(g.draw(p, Q(2, 3)), (1, Q(1, 2)))
        with self.assertRaises(ValueError):
            g.draw(p, 1)

    def test_rejected_tail(self):
        p = (Q(1), Q(0), Q(0))
        q = (Q(1, 2), Q(1, 4), Q(1, 4))
        self.assertEqual(g.limits(p, q, 0), {0, Q(1, 2), Q(3, 4), 1})
        self.assertEqual(g.move(p, q, 0, Q(1, 2)), 1)
        self.assertEqual(g.move(p, q, 0, Q(3, 4)), 2)
        self.assertEqual(g.maximal(p, q, 0, 2), Q(1, 4))

    def test_no_change(self):
        root = (Q(1),)
        child = ((Q(1, 3), Q(2, 3)),)
        out = g.audit(root, child, root, child)
        for row in out["methods"].values():
            self.assertEqual(row["equal"], 1)
            self.assertEqual(row["generated"], 0)

    def test_only_root_changes(self):
        left = (Q(1, 3), Q(2, 3))
        child = ((Q(1),), (Q(1),))
        out = g.audit(left, child, left[::-1], child)
        for row in out["methods"].values():
            self.assertEqual(row["equal"], Q(2, 3))
            self.assertEqual(row["generated"], Q(2, 3))
        self.assertEqual(out["tv"], Q(1, 3))

    def test_costs(self):
        root = (Q(1, 3), Q(2, 3))
        out = g.costs(root, root[::-1], 4)
        self.assertEqual(out["local"]["old_queries"], Q(5, 3))
        self.assertEqual(out["path"]["entries"], 16)
        self.assertEqual(out["cdf"]["entries"], 4)
