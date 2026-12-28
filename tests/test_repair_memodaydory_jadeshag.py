import unittest

import rtm_repair_memodaydory_jadeshag as m


class Ledger(unittest.TestCase):
    def test_uniform(self):
        self.assertEqual(m.check([0] * 4), m.U[0])

    def test_symmetric(self):
        self.assertEqual(m.check([1, 1, -1, 0]), m.check([-1, -1, 1, 0])[::-1])
