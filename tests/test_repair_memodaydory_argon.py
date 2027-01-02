"""Hand-check the copied control, evaluation mass and contingent tree counts."""

import unittest
from fractions import Fraction as Q
from itertools import product

import rtm_repair_memodaydory_argon as a


class TestArgon(unittest.TestCase):
    def test_intervening_fresh(self):
        path = (("ordinary", 1), ("fresh", 0), ("ordinary", 1))
        self.assertEqual(a.path_likelihood(path, 0, True), Q(7, 64))
        self.assertEqual(a.path_likelihood(path, 0, False), Q(49, 512))
        self.assertEqual(a.path_likelihood(path[:2] + (("ordinary", 0),), 0, True), 0)

    def test_fresh_first(self):
        path = (("fresh", 0), ("ordinary", 1), ("ordinary", 1))
        self.assertEqual(a.path_likelihood(path, 0, True), Q(7, 64))

    def test_cue_symmetry(self):
        for bits in product((0, 1), repeat=3):
            self.assertEqual(a.cues(bits, 0, 1), a.cues(bits, 1, 0))
        self.assertEqual(a.leaf(()), (1, Q(1, 2)))

    def test_both_branches(self):
        # A toy deterministically positive outcome leaves zero mass on the left.
        # Policies there are still syntactically different.
        table = {p: (Q(all(bit for _, bit in p)), Q(0)) for p in a.paths(2)}
        risks = list(a.trees(table, 2))
        self.assertEqual(len(risks), 19)
        self.assertEqual(risks.count(a.Risk(Q(1), Q(0))), 3)
        self.assertEqual(max(r.units for r in risks), 6)

    def test_dominance_and_equal_cost(self):
        p = a.Risk(Q(1), Q(1, 4))
        q = a.Risk(Q(2), Q(1, 8))
        counts = {p: 3, q: 5, a.Risk(Q(1), Q(3, 8)): 1, a.Risk(Q(3), Q(1, 8)): 2}
        self.assertEqual(list(a.frontier(counts)), [p, q])
        result = a.lower(counts, Q(1, 8))
        self.assertEqual(result["plans"], 8)
        self.assertEqual(result["loss"], Q(3, 8))


if __name__ == "__main__":
    unittest.main()
