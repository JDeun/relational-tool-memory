import unittest
from collections import Counter

import rtm_repair_memodaydory_cobaltswallow as r


class Schedule(unittest.TestCase):
    def test_seed_paths(self):
        self.assertEqual(
            Counter(t for s in r.SEEDS for t in r.order(s)),
            Counter(list(range(12)) * 2),
        )
        self.assertEqual(
            len(
                {
                    s + 60000 + 100 * (s % 1000 - 1) + t
                    for s in r.SEEDS
                    for t in r.order(s)
                }
            ),
            24,
        )
        for j in range(3):
            for shared in (0, 1):
                self.assertCountEqual(r.modes(j, shared), r.ARMS)
