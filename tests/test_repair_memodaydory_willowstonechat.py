import unittest

import rtm_repair_memodaydory_willowstonechat as r


class Acceptance(unittest.TestCase):
    def test_trial(self):
        seed = 301566001
        coef = r.m.fit(seed + 50000, 1)[1]
        weights, _ = r.learn(seed + 60000, coef, 1)
        out = r.run(seed, 3, "return", True, coef, r.damage(seed, 3, 3), weights)
        self.assertEqual(out["scores"]["direct"], out["scores"]["memory"])

    def test_gate(self):
        init = r.np.ones((2, 2, 10, 2)) / 40
        z = r.trust(init, {"memory": r.np.ones(3)})
        self.assertAlmostEqual(z["memory"] + z["reverse"], 1.0)
        self.assertEqual(r.state(init, z["memory"], "memory").size, 31)
