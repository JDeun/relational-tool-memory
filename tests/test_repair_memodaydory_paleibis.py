import unittest
from collections import Counter

import rtm_repair_memodaydory_paleibis as r


class Order(unittest.TestCase):
    def test_repeats(self):
        self.assertEqual(
            Counter(i for s in r.SEEDS for i in r.order(s)),
            Counter(list(range(12)) * 2),
        )
        for j in range(3):
            for flag in (0, 1):
                self.assertCountEqual(r.modes(j, flag), r.ARMS)

    def test_ten(self):
        self.assertEqual(len(r.ARMS), 20)
        self.assertEqual(
            {a.split("_")[0] for a in r.ARMS},
            {
                "memory",
                "external",
                "ee",
                "eh",
                "he",
                "hh",
                "previous",
                "old",
                "raw",
                "adapter",
            },
        )
        self.assertEqual(r.world.paths()[2], (25, 27, 34))
