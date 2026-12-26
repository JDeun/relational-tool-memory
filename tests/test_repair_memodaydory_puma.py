import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_puma as p


def hand(tree, law="nominal", fee=0):
    leaves = [(path, p.answers(path)) for path in p.paths(tree)]
    return p.score(leaves, law, fee)


class TestPuma(unittest.TestCase):
    def test_stop(self):
        self.assertEqual(p.answers(()), (-1, -1, -1, -1))
        obs = hand(None)
        self.assertEqual(obs["mean"]["net"], Q(1, 2))
        self.assertEqual(obs["conditional"]["---"]["hit"], Q(3, 8))

    def test_single_observation(self):
        obs = hand([0, None, None], fee=16)["mean"]
        self.assertEqual(obs["A"], Q(7, 8))
        self.assertEqual(obs["B"], Q(1, 2))
        self.assertEqual(obs["AB"], Q(1, 2))
        self.assertEqual(obs["S"], Q(9, 16))
        self.assertEqual(obs["net"], Q(75, 128))

    def test_conditional_switch(self):
        data = hand([2, [0, None, None], None], fee=4)
        self.assertEqual(data["leaves"], 3)
        self.assertEqual(data["conditional"]["+++"]["switches"], Q(1, 8))
        self.assertEqual(data["conditional"]["---"]["reads"], Q(15, 8))
        self.assertEqual(data["mean"]["hit"] - data["mean"]["net"], Q(7, 256))

    def test_law_changes(self):
        tree = [3, None, None]
        self.assertEqual(hand(tree, "weak_3")["mean"]["AB"], Q(5, 8))
        self.assertEqual(hand(tree, "reverse_all")["mean"]["S"], Q(5, 16))
        self.assertEqual(hand(tree, "reverse_3")["mean"]["AB"], Q(3, 4))
        obs = hand(tree, "coupled")
        self.assertEqual(len(obs["conditional"]), 4)
        self.assertEqual(obs["mean"]["AB"], Q(15, 16))
        self.assertEqual(p.mass(((2, 1),), (1, -1, 1), "reverse_3"), 14)
        self.assertEqual(p.mass(((2, 1),), (1, -1, 1), "reverse_all"), 2)

    def test_bad_tree(self):
        for tree in ([4, None, None], [1, None], [False, None, None]):
            with self.assertRaises(ValueError):
                list(p.paths(tree))
