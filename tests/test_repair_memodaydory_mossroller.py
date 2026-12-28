import unittest
from collections import Counter

import rtm_repair_memodaydory_mossroller as r


class Order(unittest.TestCase):
    def test_repeats(self):
        self.assertEqual(
            Counter(i for s in r.SEEDS for i in r.order(s)),
            Counter(list(range(12)) * 2),
        )
        for j in range(3):
            for flag in (0, 1):
                self.assertCountEqual(r.modes(j, flag), r.ARMS)

    def test_eight(self):
        self.assertEqual(len(r.ARMS), 16)
        self.assertEqual(
            {a.split("_")[0] for a in r.ARMS},
            {"memory", "raw", "adapter", "external", "binary", "old", "stream", "high"},
        )
        self.assertEqual(r.engine.world.paths()[2], (25, 28, 33))
