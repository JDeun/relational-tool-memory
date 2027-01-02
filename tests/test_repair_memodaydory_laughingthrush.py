import unittest

import rtm_repair_memodaydory_laughingthrush as a


class Reward(unittest.TestCase):
    def test_scale(self):
        v = {"correct": "5", "early": "1/8", "miss": "1", "delay": "2"}
        self.assertEqual(a.score(v, 0), 5)
        self.assertEqual(
            a.score(v, 4), 5 - a.Q(1, 8) - a.Q(5, 4) * (1 - a.Q(7, 8) ** 7)
        )
