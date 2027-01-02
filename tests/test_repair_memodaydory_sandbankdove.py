import unittest

import rtm_repair_memodaydory_sandbankdove as r


class Feedback(unittest.TestCase):
    def test_paths(self):
        self.assertEqual(len(set(r.RUN)), 12)

    def test_live(self):
        seed = 296966001
        coef = r.m.fit(seed + 50000, 1)[1]
        models, _stats = r.learn(seed + 60000, coef, 1)
        v = r.run(seed, 3, "return", True, coef, r.damage(seed, 3, 3), models)
        self.assertEqual(v["scores"]["memory"], v["scores"]["direct"])
        self.assertGreater(min(v["nll"]), 0)
