import unittest

import rtm_repair_memodaydory_tigerheron as t


class Pairs(unittest.TestCase):
    def test_prior(self):
        self.assertEqual(t.row(0)["joint"], t.row(0)["individual"])
        self.assertLess(t.p.Q(t.row(0)["joint"][1]), t.p.Q(9, 16) ** 2)
