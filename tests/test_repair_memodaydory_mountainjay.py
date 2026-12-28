import unittest

import rtm_repair_memodaydory_mountainjay as m


class Budget(unittest.TestCase):
    def test_none(self):
        t = m.solve(1)
        self.assertEqual((t["depth"], t["average"]), (0, "0"))

    def test_one(self):
        self.assertEqual(m.solve(2)["depth"], 1)
