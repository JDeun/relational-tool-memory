"""Small constructed laws for ASTROLABE."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_astrolabe as a


class TestAstrolabe(unittest.TestCase):
    def test_tie_only(self):
        lines = [(2, 2), (3, 1), (1, 3), (3, 1), (1, 1)]
        self.assertEqual(
            a.feasible(lines),
            {0: (Q(1, 2), Q(1, 2)), 1: (0, Q(1, 2)), 2: (Q(1, 2), 1), 3: (0, Q(1, 2))},
        )
        self.assertEqual(a.regions(lines)[2], (Q(1, 2), (0, 1, 2, 3)))
        self.assertEqual(a.endpoint_loss(lines, 1, 2)[1], 0)

    def test_hidden_middle(self):
        lines = [(4, 0), (0, 4), (3, 3)]
        self.assertEqual(a.feasible(lines)[2], (Q(1, 4), Q(3, 4)))
        self.assertEqual(a.endpoint_loss(lines, 0, 1), (Q(1, 2), 1))

    def test_endpoints(self):
        lines = [(1, 0), (0, 1), (1, 1)]
        self.assertEqual(a.regions(lines), [(0, (0, 2)), (Q(1, 2), (2,)), (1, (1, 2))])
        self.assertEqual(a.endpoint_loss(lines, 0, 1), (Q(1, 2), Q(1, 2)))

    def test_truth_table(self):
        rows = [[int(i == j) for j in range(4)] for i in range(4)]
        self.assertEqual([v[1] for v in a.branch_hits(rows, 1, 3)], [58, 61, 198, 243])

    def test_audit(self):
        hits = [(128, 128), (128, 0), (0, 128)] + [(64, 64)] * 4
        self.assertEqual(a.scores(hits)[:6], (128, 128, 120, 248, -8, 120))
        a.check_direct(hits, hits, Q(1, 3), 3)

    def test_tied_action(self):
        hits = [(128, 128), (68, 60), (60, 68)] + [(64, 64)] * 4
        a.check_direct(hits, hits, Q(1, 3), 0)
        self.assertEqual(a.switches([False, True, False]), 2)
