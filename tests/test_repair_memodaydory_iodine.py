import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_iodine as i


class Iodine(unittest.TestCase):
    def test_ties(self):
        self.assertEqual(i.sign((0, -0.01, 0.1, -0.0)), (1, -1, 1, 1))

    def test_selection(self):
        x = (-1,) * 6
        self.assertEqual(i.branch(x, "select", 1), (0, 0))
        self.assertEqual(i.branch(x[:5] + (1,), "select", 1), (2, 1))

    def test_copy(self):
        x = (-1,) * 6
        self.assertEqual(i.branch(x, "copy", 1), (0, 1))
        self.assertEqual(i.branch(x, "blind", 1), (1, 1))

    def test_fix_lose(self):
        s = i.empty()
        y = (1,) * 4
        i.add(s, y, (1, 1, 1, -1), (1, -1, 1, 1), (0, -1, 0, 1), 1, 6)
        row = i.summary(s)
        self.assertEqual(row["hit"], Q(3, 4))
        self.assertEqual(row["joint"], 0)
        self.assertEqual(row["fix"], Q(1, 4))
        self.assertEqual(row["lose"], Q(1, 4))
        self.assertEqual(row["net"], -Q(1, 256))
        self.assertEqual(row["qmse"], [1, 4, 1, 0])
        self.assertEqual(row["qbrier"], [0.25, 1, 0.25, 0])

    def test_joint(self):
        s = i.empty()
        a = (1,) * 4
        b = (-1,) * 4
        i.add(s, a, a, a, a, 0, 3)
        i.add(s, a, a, b, b, 0, 1)
        row = i.summary(s)
        self.assertEqual(row["joint"], Q(3, 4))
        self.assertEqual(row["net"], -Q(1, 4))
