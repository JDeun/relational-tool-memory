import unittest

import numpy as np
import rtm_repair_memodaydory_jetpuffin as t


class Shift(unittest.TestCase):
    def test_component(self):
        rng = np.random.default_rng(893)
        old, now, _ = t.data(rng, 16, 1)
        a, c, g, _ = t.models(old, now)
        np.testing.assert_allclose(a["joint"][1], c[3][1])
        np.testing.assert_allclose(a["half"][1], 0.5 * (c[0][1] + c[3][1]))
        self.assertEqual(g["whole"][1], 0)
        self.assertEqual(g["whole_soft"][2], 0)
        for pair in a.values():
            self.assertAlmostEqual(pair[0].sum(), 1)

    def test_bound(self):
        t1 = t.one(np.random.default_rng(854), 16, 3)["arms"]
        for k, x in t1.items():
            for j in (0, 1):
                for m in (0, 3):
                    self.assertLessEqual(x[j][m], t1["oracle"][j][m] + 1e-9, k)
