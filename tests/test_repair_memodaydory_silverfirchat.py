import unittest

import numpy as np
import rtm_repair_memodaydory_silverfirchat as r


class Future(unittest.TestCase):
    def test_variance(self):
        w = np.array([[[0.4, 0.6]]])
        z = np.array([[[[0.25, 0.75], [0.75, 0.25]]]])
        self.assertAlmostEqual(r.value(w, z).item(), 0.12)
        s = np.arange(160, dtype=float).reshape(4, 2, 10, 2)
        for v in r.alternatives(s):
            np.testing.assert_allclose(r.m.marginal(s), r.m.marginal(v))

    def test_shift(self):
        seed = 290366001
        coef = r.m.fit(seed + 50000, 1)[1]
        result = r.run(seed, 4, "switch", True, coef)
        self.assertEqual(len(result["probe"]), 5)
        self.assertEqual(result["scores"]["memory"], result["scores"]["direct"])
