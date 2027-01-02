import unittest

import rtm_repair_memodaydory_bluepondkite as r


class Prefix(unittest.TestCase):
    def test_count(self):
        self.assertEqual(
            [len({tuple(x[:k]) for x in r.MASK}) for k in range(1, 5)], [2, 4, 5, 6]
        )

    def test_live(self):
        seed = 296366001
        v = r.run(
            seed, 3, "return", True, r.m.fit(seed + 50000, 1)[1], r.damage(seed, 3, 3)
        )
        self.assertEqual(v["early"] + v["calls"], 40)
        self.assertEqual(v["scores"]["memory"], v["scores"]["bounded"])
