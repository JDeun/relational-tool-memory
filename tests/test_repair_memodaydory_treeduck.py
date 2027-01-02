import unittest

import rtm_repair_memodaydory_treeduck as t


class Prices(unittest.TestCase):
    def test_tie(self):
        self.assertEqual(t.cost(0, t.Q(1, 252), 4)[0], t.cost(0, t.Q(1, 252), 4)[1])
        self.assertEqual(t.cost(0, 0, 4), (1, 0))
