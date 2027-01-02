import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_nilgai as n


class NilgaiTest(unittest.TestCase):
    def test_coin_is_sticky_for_one_case(self):
        # A fair new sign can disagree with the first only after a fresh draw.
        p = 1 - n.H
        for mode, expected in (("case", p / 8), ("request", p**2 / 8)):
            w = n.distribution(Q(0), Q(0), mode, "nominal")
            self.assertEqual(w[1, -1, -1], expected)
            self.assertEqual(w[1, -1], p / 4)

    def test_previous_and_always(self):
        p = 1 - n.H
        for mode in ("case", "request"):
            w = n.distribution(Q(0), Q(0), mode, "previous")
            self.assertEqual(w[1, -1, -1], p / 4 * (n.H + p / 2))
            v = n.distribution(Q(0), Q(0), mode, "always")
            self.assertEqual(v[1, 1, 1, 1], Q(1, 2))
            self.assertEqual(v[1, -1], 0)
        for law in n.LAWS:
            w = n.distribution(Q(0), Q(0), "weak", law)
            self.assertEqual(w[1, -1, -1], Q(1, 8))

    def test_same_case_error_persists(self):
        w = n.distribution(Q(-1, 2), Q(1), "weak", "nominal")
        self.assertEqual(w[1, 1, 1], Q(1, 4))
        self.assertEqual(w[-1, 1], 0)
        tree = ["X", ["Y", -1, 1], ["X", 0, 1]]
        row = n.replay(list(n.leaves(tree, 2)), w, Q(-1, 2), Q(1, 512))
        self.assertEqual(row["trust"], Q(1, 16))
        self.assertEqual(row["reverse"], Q(3, 4))
        self.assertEqual(row["counts"], [Q(5, 4), Q(3, 4), 0, 0])
        self.assertEqual(row["reached"], [1, Q(3, 4), 0, 0])
        self.assertEqual(row["depth"][2], 1)
        self.assertEqual(row["net"], Q(3, 4) - Q(1, 32) - Q(2, 512))

    def test_two_fourth_calls_and_early_exit(self):
        w = n.distribution(Q(0), Q(0), "request", "always")
        tree = 0
        for action in reversed("XYYYXYYY"):
            tree = [action, -1, tree]
        row = n.replay(list(n.leaves(tree, 4)), w, Q(0), Q(0))
        self.assertEqual(row["depth"][1], Q(1, 2))
        self.assertEqual(row["depth"][5], Q(1, 4))
        self.assertEqual(row["depth"][8], Q(1, 4))
        self.assertEqual(row["counts"][3], Q(3, 4))
        self.assertEqual(row["reached"][3], Q(1, 2))
        self.assertEqual(row["fallback"], Q(1, 4))

    def test_invalid_plans(self):
        deep = 0
        for _ in range(9):
            deep = ["X", deep, 0]
        for tree in (deep, True, ["Z", 1, 0], ["Y", 1, 1], ["X", 0, ["Y", 1, 1]]):
            with self.assertRaises(ValueError):
                list(n.leaves(tree, 1))

    def test_weighted_drop(self):
        left = {"by_env": [{"net": Q(i == 0)} for i in range(6)]}
        right = {"by_env": [{"net": Q(0)}] * 6}
        gap = n.compare(left, right)
        self.assertEqual(gap["mean"], Q(1, 4))
        self.assertEqual(gap["drop"][:4], [0, Q(2, 7), Q(2, 7), Q(1, 3)])
