import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_beech as b


class Beech(unittest.TestCase):
    def test_shared_fault(self):
        for r in b.SIGNS:
            self.assertEqual(
                b.initial((1, 1, 1), 1, 1, r), F(49 * 15 + 3 * 7, 8 * 4 * 8 * 8 * 16)
            )

    def test_mass(self):
        self.assertEqual(sum(b.posterior_mass((1, 1, 1), ())), F(191, 1024))

    def test_observed_check(self):
        abc = (1, -1, 1)
        prior = b.posterior_mass(abc, ())
        following = [b.posterior_mass(abc, ((0, obs),)) for obs in b.SIGNS]
        for i, (x, _) in enumerate(b.CHOICES):
            self.assertEqual(sum(row[i] for row in following), prior[i])
            self.assertEqual(following[1][i] / prior[i], F(13 if x > 0 else 3, 16))

    def test_ties(self):
        self.assertEqual(b.decode([1, 2, 2, 1]), (1, -1))
        scores = {(0, 1, 1): {"net": 1}, (0, -1, -1): {"net": 1}}
        self.assertEqual(b.best(scores), (0, -1, -1))
        scores[b.EMPTY] = {"net": 1}
        self.assertEqual(b.best(scores), b.EMPTY)

    def test_options(self):
        trees = set(b.decision_trees())
        self.assertEqual(len(trees), 65)
        self.assertEqual(len(set(b.fixed_plans())), 11)
        self.assertLess(set(b.fixed_plans()), trees)
        for first, low, high in trees - {b.EMPTY}:
            self.assertNotIn(first, (low, high))

    def test_variable_depth(self):
        abc = (-1, 1, 1)
        plan = (1, b.STOP, 3)
        self.assertEqual(len(list(b.paths(plan))), 3)
        s = b.score(abc, plan)
        self.assertEqual(s["V"], s["mass"])
        self.assertEqual(s["K"], sum(b.posterior_mass(abc, ((1, 1),))))
        self.assertEqual(s["calls"], s["K"] + s["V"])
        self.assertEqual(s["net"], s["joint"] - s["calls"] / 64)
