import unittest

import rtm_repair_memodaydory_garnetkite as k


class End(unittest.TestCase):
    def test_rank(self):
        self.assertEqual(k.a.rank(k.A), 3)
        self.assertEqual(k.counter(-1), [[0, 0], -1])
