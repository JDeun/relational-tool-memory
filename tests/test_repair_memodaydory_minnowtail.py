import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_minnowtail as m


class MinnowtailTest(unittest.TestCase):
    def test_paths(self):
        self.assertEqual(m.reply("10/1", 0, 1), (0, 2))
        self.assertEqual(m.reply("10/1", 1, 1), (1, 1))
        self.assertEqual(m.reply("0", 1, 0), (0, 0))
        self.assertEqual(m.fold("11/0", 1), "00/1")
        self.assertEqual(m.compact("11/1"), "1")

    def test_residuals(self):
        info = m.memory(("0", "01/0"))
        self.assertEqual(info["states"], [4, 4, 2])
        self.assertEqual(info["bits"], [2, 2, 1])

    def test_missing_branch(self):
        table = m.ranks((0, 0, 8, 9), ((0, 0, 0, 9), (0, 0, 1, 9)), Q(1, 13))
        self.assertEqual(table["0/01"], (34 - 16 * 13, 34, "0/01"))
        self.assertEqual(min(table, key=table.get), "0/01")
        self.assertEqual(table["11/01"][:2], table["0/01"][:2])
