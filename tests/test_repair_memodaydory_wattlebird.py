import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_wattlebird as w


class Hand(unittest.TestCase):
    def test_conditioned_branches(self):
        self.assertEqual(w.DEN, (352, 672))
        for kind in (0, 1):
            branches = list(w.children(w.ROOT, kind))
            self.assertEqual([p for p, _ in branches], [F(11, 32), F(21, 32)])
        self.assertEqual(w.weights((1, 0, 0, 0)), (137, 121, 105))
        nxt = {c: p for p, c in w.children((1, 0, 0, 0), 0)}
        self.assertEqual(nxt[(2, 0, 0, 0)], F(137**2 + 121**2 + 105**2, 363 * 352))

    def test_hand_map(self):
        # Hypothetical single disagreement-class sample. Under current
        # disagreement keep wins, while current agreement favors swap.
        row = w.fixed(1, 0)
        self.assertEqual(row.identification, F(137 + 247, 3 * 352))
        self.assertEqual(row.tools, 1)
        self.assertEqual(row.same - row.net(4), F(1, 128))

    def test_random_hand(self):
        # Three random tools. Mix the four conditional designs by hand.
        u, v = F(11, 32), F(21, 32)
        x = w.random_tools(3)
        self.assertEqual(x.disagree, 3 * u)
        self.assertEqual(x.agree, 3 * v)
        expected = sum(
            weight * w.fixed(j, 3 - j).same
            for j, weight in enumerate((v**3, 3 * u * v * v, 3 * u * u * v, u**3))
        )
        self.assertEqual(x.same, expected)

    def test_tiny_horizon(self):
        no = w.optimize(2, limit=0)
        self.assertEqual(no["first"], "stop")
        self.assertEqual(no["none"]["map"], F(1, 3))
        self.assertEqual(no["none"]["same"], no["none"]["reversed"])
        one = w.optimize(2, limit=1)
        self.assertEqual(one["gainVsFixed"], 0)
        self.assertEqual(one["adaptive"]["tools"], 0)
