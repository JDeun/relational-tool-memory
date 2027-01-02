import unittest

import numpy as np
import rtm_repair_memodaydory_dawnquarryrail as r


class Influence(unittest.TestCase):
    def test_pick(self):
        self.assertEqual(r.select(np.zeros(5)), 0)
        self.assertEqual(r.select(np.log([1.0, 1.0, 1.0, 1.11, 0.5])), 3)

    def test_live(self):
        seed = 298566001
        v = r.run(
            seed, 3, "return", True, r.m.fit(seed + 50000, 1)[1], r.damage(seed, 3, 3)
        )
        self.assertEqual(v["scores"]["memory"], v["scores"]["direct"])
        self.assertEqual(v["tally"][0][0], sum(bool(x) for x in v["picks"]))
