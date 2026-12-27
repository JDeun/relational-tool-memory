import unittest

import rtm_repair_memodaydory_woodcocktree as t


class Count(unittest.TestCase):
    def test_four(self):
        x = t.costs(4, 2)
        self.assertEqual(x["soft"], 588)
        self.assertEqual(x["native"], 1080)
        self.assertEqual(x["contract_one"], 556)
