import unittest

import rtm_repair_memodaydory_tealpondpipit as r


class Masks(unittest.TestCase):
    def test_order(self):
        self.assertEqual([r.index(f) for f in r.MASK], list(range(6)))

    def test_intervene(self):
        seed = 298166001
        v = r.run(
            seed, 3, "return", True, r.m.fit(seed + 50000, 1)[1], r.damage(seed, 3, 3)
        )
        self.assertEqual(len(v["paired"]), 6)
        self.assertEqual(v["scores"]["memory"], v["scores"]["direct"])
        self.assertEqual(len({z["scores"]["discard"][2] for z in v["paired"]}), 1)
