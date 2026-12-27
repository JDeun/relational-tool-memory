import unittest

import rtm_repair_memodaydory_nightfinch as n


class Separation(unittest.TestCase):
    def test_collision(self):
        self.assertEqual(n.accuracy([0, 0]), 0.5)
        self.assertEqual(n.mean(1, -1, 2, 2, "force"), 0)

    def test_separate(self):
        self.assertAlmostEqual(n.accuracy([-1, 1]), 0.8413447460685429)
        self.assertEqual(n.mean(-1, 1, 2, 2, "mute"), -2)
