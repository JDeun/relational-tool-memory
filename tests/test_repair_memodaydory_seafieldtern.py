import unittest

import numpy as np
import rtm_repair_memodaydory_seafieldtern as r


class Intervention(unittest.TestCase):
    def test_uncertainty(self):
        w = np.array([0.25, 0.75])
        self.assertAlmostEqual(r.gain(w, np.array([0.4, 0.4])), 0)
        self.assertAlmostEqual(r.gain(w, np.array([1.0, 0.0])), 0.25 * 0.75)

    def test_paths(self):
        seed = 291166001
        coef = r.m.fit(seed + 50000, 1)[1]
        out = r.run(seed, 0, "return", True, coef, False)
        self.assertEqual(len(out["curves"]), 4)
        self.assertEqual(len(out["trust"]), 21)
        self.assertEqual(out["scores"]["direct"], out["scores"]["memory"])
        self.assertEqual(out["scores"]["oracle"][:3], out["scores"]["retain"][:3])
