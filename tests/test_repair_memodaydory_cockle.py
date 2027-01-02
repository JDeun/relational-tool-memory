import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_cockle as f


class Cockle(unittest.TestCase):
    def test_independent_A_does_not_update_B(self):
        self.assertEqual(f.beliefs(f.latent(Q(0), 0))["B_positive"], Q(1, 2))

    def test_mechanism_and_agreement(self):
        law = {(True, 1, 1): Q(2, 3), (False, 1, 1): Q(1, 3)}
        self.assertEqual(f.beliefs(law)["equal"], 1)
        self.assertEqual(f.beliefs(law)["shared"], Q(2, 3))

    def test_stop_on_tie(self):
        self.assertEqual(f.solve(Q(1), 0, 0, Q(3, 8), 1), (Q(1, 2), 1))

    def test_prefer_B_over_A(self):
        net, tree = f.solve(Q(1), 0, 0, Q(1, 4), 1)
        self.assertEqual(tree, ("B", 1, -1))
        self.assertEqual(net, Q(5, 8))

    def test_reached_nodes_only(self):
        law = {(False, -1, 1): Q(1)}
        row = f.score(("B", 1, ("A", -1, 1)), law, Q(1, 4))
        self.assertEqual(row["B"], 1)
        self.assertEqual(row["A"], Q(1, 8))
        self.assertEqual(row["hits"], Q(63, 64))
        self.assertEqual(row["cost"], Q(9, 32))

    def test_oracle(self):
        law = {(False, a, b): Q(1, 4) for a, b in f.PAIRS}
        self.assertEqual(f.oracle_A(law)["B_hits"], Q(1, 2))
        self.assertEqual(f.oracle_A(law)["mechanism_hits"], 1)

    def test_small_tree_order(self):
        self.assertEqual(len(f.trees(1)), 10)
        self.assertEqual(f.trees(1)[2], ("B", 1, 1))
