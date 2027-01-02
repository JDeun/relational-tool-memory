import unittest

import rtm_repair_memodaydory_silverarchkite as r


class Policy(unittest.TestCase):
    def test_lock(self):
        self.assertEqual(
            [r.select_weight(k, 0.8, True) for k in r.ARMS[2:]],
            [1.0, 0.0, 0.8, 0.5, 0.0],
        )

    def test_choose(self):
        seed = 298366001
        v = r.run(
            seed, 3, "return", True, r.m.fit(seed + 50000, 1)[1], r.damage(seed, 3, 3)
        )
        self.assertEqual(
            v["paired"][v["chosen"]]["scores"]["memory"], v["scores"]["direct"]
        )
        self.assertEqual(v["affected"][0], 0)
