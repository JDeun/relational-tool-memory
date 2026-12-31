import unittest

import numpy as np
import rtm_repair_memodaydory_oceanfieldjay as r


class Action(unittest.TestCase):
    def test_loss(self):
        p = np.zeros((2, 3, 2, 4))
        p[0, 0, 0] = [0.6, 0.4, 0, 0]
        p[0, 1, 0] = [0.1, 0.2, 0.3, 0.4]
        p[1, 2, 0] = [0.5, 0.5, 0, 0]
        regret = r.losses(p, 1, 0, np.eye(4)[1])
        self.assertAlmostEqual(regret[0], 0.2)
        self.assertAlmostEqual(regret[1], 0.2)

    def test_restore(self):
        seed = 284166001
        w, _ = r.f.develop(seed + 30000, 1)
        m = r.b.reader(seed + 40000, w, 1)
        models = r.d.fit(seed + 50000, 1)
        value = r.run(seed, 1, "return", True, w, m, r.lut.catalog(w), models)
        self.assertEqual(value["scores"]["memory"], value["scores"]["direct"])
        self.assertTrue(
            all(len(v) == 24 and np.min(v) >= -1e-11 for v in value["loss"].values())
        )
