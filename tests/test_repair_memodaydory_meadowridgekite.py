import unittest

import rtm_repair_memodaydory_meadowridgekite as r


class Return(unittest.TestCase):
    def test_gate(self):
        self.assertEqual(
            [r.adjust(x, "memory") for x in (0.44, 0.45, 0.5, 0.55, 0.56)],
            [0, 0.45, 0.5, 0.55, 1],
        )
        self.assertEqual(r.adjust(0.44, "wide"), 0.44)

    def test_live(self):
        seed = 297366001
        v = r.run(
            seed, 3, "return", True, r.m.fit(seed + 50000, 1)[1], r.damage(seed, 3, 3)
        )
        self.assertEqual(v["tail"][0] + v["resume"], 20)
        self.assertEqual(v["scores"]["memory"], v["scores"]["direct"])
