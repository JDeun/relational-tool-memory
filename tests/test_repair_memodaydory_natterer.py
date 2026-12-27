import unittest

from rtm_repair_memodaydory_natterer import choose


class Rank(unittest.TestCase):
    def test_tie(self):
        self.assertEqual(choose([0.5, 0.5 + 1e-15, 0.9], [0, 1]), 0)
        self.assertEqual(choose([0.5, 0.5 + 1e-15, 0.9], range(3)), 2)
