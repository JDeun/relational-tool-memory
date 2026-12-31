import unittest

import rtm_repair_memodaydory_redmossfinch as r


class Paired(unittest.TestCase):
    def test_range(self):
        self.assertEqual(len(set(r.RUN)), 11)

    def test_live(self):
        seed = 297166001
        coef = r.m.fit(seed + 50000, 1)[1]
        models, stats = r.learn(seed + 60000, coef, 1)
        v = r.run(seed, 3, "return", True, coef, r.damage(seed, 3, 3), models)
        self.assertEqual(v["scores"]["memory"], v["scores"]["direct"])
        self.assertEqual(stats["grid"]["memory"][0], 0)
        self.assertEqual(len(stats["random"]["instant"]), 6)
