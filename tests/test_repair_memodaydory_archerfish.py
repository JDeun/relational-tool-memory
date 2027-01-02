import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_archerfish as f


class Mechanism(unittest.TestCase):
    def test_intervention(self):
        self.assertEqual(f.structural("X", -1, 1, "do"), 1)
        self.assertEqual(f.structural("U", -1, 1, "do"), -1)

    def test_alias(self):
        masses = f.replay((("ordinary", -1, 1),))
        self.assertEqual(masses[:2], masses[2:])

    def test_same_sign(self):
        self.assertEqual(
            f.check((("do", -1, -1), ("ordinary", 1, 1)), (1, 1)), (1, 1, "U")
        )

    def test_revocation(self):
        changes = f.revise((("do", -1, -1), ("ordinary", 1, 1)), 0)
        self.assertEqual(changes["correct"][1], (1, -1, "X"))
        self.assertEqual(changes["drop"][0], (1, 0))
        self.assertEqual(changes["undo"][1], (1, 1, "U"))

    def test_tie(self):
        self.assertEqual(f.accuracy(0), Q(1, 2))
        self.assertEqual(f.accuracy(2), Q(7, 8))
        self.assertEqual(f.solve(0, 0, 1, Q(3, 16), ("do",)), (Q(1, 4), f.STOP))

    def test_leave_unbought(self):
        paths = list(f.leaves(("ordinary", f.STOP, ("do", f.STOP, f.STOP))))
        self.assertEqual(sum(len(path) == 1 for path in paths), 2)
        self.assertEqual(sum(len(path) == 2 for path in paths), 8)
