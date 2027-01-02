import unittest

import rtm_repair_memodaydory_starfrontlet as m


class Independent(unittest.TestCase):
    def test_streams(self):
        self.assertEqual(len(m.SEEDS), 8)
        self.assertFalse(set(m.SEEDS) & set(m.model.SEEDS))
        offsets = [0, 1000, 1100, 2000, 3000, 4000, 4100, 10000] + [
            s + 1000 * j for s in (20000, 30000) for j in range(5)
        ]
        seeds = [i + j for a in (m.SEEDS, m.model.SEEDS) for i in a for j in offsets]
        self.assertEqual(len(seeds), len(set(seeds)))
