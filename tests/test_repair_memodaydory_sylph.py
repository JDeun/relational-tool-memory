import unittest

import rtm_repair_memodaydory_sylph as m


class Independent(unittest.TestCase):
    def test_streams(self):
        self.assertEqual(len(m.SEEDS), 8)
        self.assertFalse(set(m.SEEDS) & set(m.model.SEEDS))
        offsets = [0, 1000, 1100, 2000, 3000, 4000, 4100, 10000] + list(
            range(20000, 25000, 1000)
        )
        seeds = [i + j for a in (m.SEEDS, m.model.SEEDS) for i in a for j in offsets]
        self.assertEqual(len(seeds), len(set(seeds)))
