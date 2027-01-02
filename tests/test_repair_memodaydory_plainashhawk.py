import unittest

import rtm_repair_memodaydory_plainashhawk as r


class Live(unittest.TestCase):
    def test_independent(self):
        self.assertEqual(len(set(r.TAGS)), 9)
        self.assertEqual(r.TAGS[0], "memory")

    def test_requests(self):
        seed = 294766001
        coef = r.m.fit(seed + 50000, 1)[1]
        models, _ = r.learn(seed + 60000, 1)
        v = r.run(seed, 2, "again", False, coef, True, models)
        self.assertEqual(v["scores"]["memory"], v["scores"]["direct"])
        self.assertEqual(v["scores"]["shared_isolated"][3], 0)
        self.assertLess(v["error"], 1e-10)
