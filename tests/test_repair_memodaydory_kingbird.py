import unittest

import rtm_repair_memodaydory_kingbird as k


class Independent(unittest.TestCase):
    def test_rank(self):
        self.assertEqual(k.rank([[0, 0, 1], [0, 1, 2], [0, 2, 4]]), 2)
        self.assertEqual(k.prob(k.D[0], k.Y[0], (0, 1), "none"), k.Q(81, 256))
        self.assertEqual(
            k.prob(k.D[0], k.Y[0], (0, 1), "global"), (k.Q(81, 256) + k.Q(3, 4)) / 2
        )
