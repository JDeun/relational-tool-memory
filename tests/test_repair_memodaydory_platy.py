import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_platy as p


class PlatyTest(unittest.TestCase):
    def test_tree(self):
        self.assertEqual(len(set(p.TREES)), 38)
        self.assertEqual(p.tree_action("0/10", 1, 0), (1, 2))
        self.assertEqual(p.tree_action("0/10", 0, 1), (0, 1))
        self.assertEqual(p.tree_action("1", 0, 0), (1, 0))

    def test_perfect_copy(self):
        law = p.scores(Q(0), Q(1, 2), Q(0), Q(1), Q(1, 10))
        self.assertEqual(law["0/1"], p.Score(Q(3, 4), 1, Q(13, 20)))
        self.assertEqual(law["01/01"].hits, law["0/1"].hits)
        self.assertEqual(p.choose([law]), "0/1")

    def test_relative_safety(self):
        def score(value):
            return p.Score(value, 0, value)

        laws = [
            {"0": score(Q(1, 5)), "1": score(Q(2, 5))},
            {"0": score(Q(4, 5)), "1": score(Q(1, 2))},
        ]
        self.assertEqual(p.choose(laws), "1")
        self.assertEqual(p.choose(laws, relative=True), "0")

    def test_expected_and_countwise_losses_differ(self):
        law = {
            "0": p.Score(Q(1, 4), 0, Q(1, 4)),
            "1": p.Score(Q(3, 4), 0, Q(3, 4)),
            "0/0": p.Score(Q(1, 4), 1, Q(1, 4) - p.PRICE),
        }
        row = p.summarize(["0/0", "1"], p.binomial(1, Q(1, 3)), law, "1")
        self.assertEqual(row["net_loss_counts"], [0])
        self.assertEqual(row["net_loss_probability"], Q(2, 3))
        self.assertEqual(row["hits_loss_probability"], 0)
        self.assertGreater(row["net_gain"], 0)
