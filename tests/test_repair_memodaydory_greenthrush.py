import unittest

import rtm_repair_memodaydory_greenthrush as g


class Replacement(unittest.TestCase):
    def test_predictive(self):
        h = (0,) * 8
        self.assertEqual(g.view(h, g.a.bank(h))[1], (g.Q(1, 8),) * 8)
        h = (1, 1) + (0,) * 6
        self.assertEqual(g.update(h, g.a.bank(h), 0, 1), g.a.bank((0, 2) + (0,) * 6))
