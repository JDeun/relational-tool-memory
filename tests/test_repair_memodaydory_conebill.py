import unittest

import rtm_repair_memodaydory_conebill as c


class Streams(unittest.TestCase):
    def test_streams(self):
        offsets = [0, 1000, 2000, 2100, 3000, 4000, 4100, 10000, 23000] + [
            b + 1000 * j for b in (40000, 60000) for j in range(5)
        ]
        ids = [
            s + 500000 + r
            for seeds in (c.SEEDS, c.w.SEEDS, c.w.q.SEEDS)
            for s in seeds
            for r in offsets
        ]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(c.SEEDS), 8)
