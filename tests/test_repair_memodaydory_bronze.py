import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_bronze as b


class TestBronze(unittest.TestCase):
    def test_joint_mass(self):
        for w in (0, 1):
            for n in (0, 1):
                self.assertEqual(sum(b.TABLE[w, n, c] for c in b.CUES), Q(1, 2))

    def test_copy(self):
        self.assertEqual(b.response(1, "C", 1, "R", 0), 0)
        self.assertEqual(b.response(1, "C", 1, "F", 0), Q(7, 8))
        self.assertEqual(b.response(1, "C", None, "R", 0), Q(7, 8))

    def test_first(self):
        self.assertIsNone(b.update(None, "F", 1))
        self.assertEqual(b.update(0, "F", 1), 0)
        self.assertEqual(b.update(0, "R", 1), 0)

    def test_fixed(self):
        self.assertEqual(b.score({"pick": "00000000"}, "I", 1)["error"], Q(1, 2))

    def test_price(self):
        val, tree = b.solve(Q(1), "joint", 1)
        self.assertEqual(val, Q(1, 2))
        self.assertEqual(tree, {"pick": "00000000"})

    def test_zero(self):
        self.assertEqual(b.terminal((0,) * 4), (0, "00000000"))
