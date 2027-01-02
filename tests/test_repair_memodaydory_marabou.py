import unittest

import rtm_repair_memodaydory_marabou as m


class Threshold(unittest.TestCase):
    def test_coin(self):
        self.assertEqual(m.dist(2, m.F(1, 2)), [m.F(1, 4), m.F(1, 2), m.F(1, 4)])
        self.assertEqual(m.choices(1, m.F(1))[0][2:], (m.F(5, 8), 0))
