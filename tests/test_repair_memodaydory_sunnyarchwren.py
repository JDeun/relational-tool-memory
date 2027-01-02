import unittest

import numpy as np
import rtm_repair_memodaydory_sunnyarchwren as r


class Choose(unittest.TestCase):
    def test_null(self):
        b = r.m.initial()
        _, rho, _ = r.project([b, b], np.array([0.5, 0.5]))
        np.testing.assert_allclose(rho, 0.5)

    def test_live(self):
        seed = 292966001
        coef = r.m.fit(seed + 50000, 1)[1]
        models = r.learn(seed + 60000, coef, 1)
        z = r.run(seed, 2, "switch", True, coef, False, models)
        self.assertEqual(z["first"][0], 0)
        self.assertEqual(z["scores"]["direct"], z["scores"]["memory"])
        self.assertEqual(z["scores"]["shared_plain"][3], 0)
