import unittest

import rtm_repair_memodaydory_cinderfernrail as r


class Partial(unittest.TestCase):
    def test_single(self):
        for flag in (True, False):
            for k in range(8):
                self.assertEqual(sum(r.partial(295366001, k, flag)), int(flag))

    def test_live(self):
        seed = 295366001
        coef = r.m.fit(seed + 50000, 1)[1]
        models, stats = r.learn(seed + 60000, coef, 1)
        self.assertEqual(len(stats["grid"]["memory"]), 6)
        v = r.run(seed, 3, "return", True, coef, True, models)
        self.assertEqual(v["scores"]["memory"], v["scores"]["direct"])
        self.assertLess(v["error"], 1e-10)
        self.assertIn("matched", v["scores"])
        self.assertEqual(sum(v["affected"]), 1)
