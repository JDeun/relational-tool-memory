import unittest

import rtm_repair_memodaydory_palmchat as c


class Streams(unittest.TestCase):
    def test_streams(self):
        ids = [
            s + 10000 * i + 1000 * j
            for seeds in (c.SEEDS, c.p.SEEDS)
            for s in seeds
            for i in range(1, 6)
            for j in range(4)
        ]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(c.p.M, 4915)
