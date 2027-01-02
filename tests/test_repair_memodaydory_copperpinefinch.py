import unittest

import numpy as np
import rtm_repair_memodaydory_copperpinefinch as r


class Recurrent(unittest.TestCase):
    def test_features(self):
        z = np.full((2, 10, 2), 0.5)
        z[0, 1, 1] = 0.2
        e, v = r.features(z, 0, True)
        self.assertEqual(len(e), 42)
        self.assertAlmostEqual(v[1], 0.3)
        self.assertEqual(sum(np.prod(s) for s in r.SHAPES), 1240)

    def test_live(self):
        seed = 294566001
        coef = r.m.fit(seed + 50000, 1)[1]
        models, stats = r.learn(seed + 60000, 1)
        self.assertEqual(len(stats["loss"]["isolated"]), 64)
        z = r.run(seed, 2, "again", True, coef, True, models)
        self.assertEqual(z["scores"]["memory"], z["scores"]["direct"])
        self.assertLess(z["error"], 1e-10)
