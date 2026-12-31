import unittest

import rtm_repair_memodaydory_lilygroveauk as r


class Threshold(unittest.TestCase):
    def test_gate(self):
        self.assertEqual(
            [r.adjust(x, "memory") for x in (0.24, 0.25, 0.5, 0.75, 0.76)],
            [0, 0.25, 0.5, 0.75, 1],
        )

    def test_policy(self):
        seed = 296566001
        v = r.run(
            seed, 3, "return", True, r.m.fit(seed + 50000, 1)[1], r.damage(seed, 3, 3)
        )
        self.assertEqual(len(v["trust"]), 21)
        self.assertEqual(v["scores"]["memory"], v["scores"]["direct"])
