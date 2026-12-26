import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_emmer as e


class EmmerTests(unittest.TestCase):
    def test_agreement(self):
        law = (0, Q(1, 2), 1)
        self.assertEqual(
            [e.same(law, j) for j in range(6)], [Q(i, 16) for i in (8, 9, 10, 10, 9, 8)]
        )

    def test_asymmetric_branch(self):
        outcomes = list(e.leaves([0, None, [3, None, None]]))
        self.assertEqual([m[0] for m, _ in outcomes], [Q(1, 2), Q(3, 16), Q(5, 16)])
        self.assertEqual(outcomes[-1][1], (1, 0, 0, 1, 0, 0))
        self.assertEqual(
            e.posterior((1, 0, 0, 0, 0, 0, 1)), (Q(1, 4), Q(1, 2), Q(3, 4))
        )

    def test_cap(self):
        tree = None
        for _ in range(9):
            tree = [2, tree, None]
        with self.assertRaises(ValueError):
            list(e.leaves(tree))

    def test_cost_and_omission(self):
        rows = [{"net": Q(i, 10), "score": Q(i + 1, 10)} for i in (2, 4, 1)]
        baseline = [{"net": Q(3, 10), "score": Q(3, 10)}] * 3
        report = e.compare(rows, baseline)
        self.assertEqual(report["losses"], [0, 2])
        self.assertEqual(report["losses_due_to_cost"], [0])
        self.assertEqual(report["drop"], [Q(-1, 20), Q(-3, 20), 0])
