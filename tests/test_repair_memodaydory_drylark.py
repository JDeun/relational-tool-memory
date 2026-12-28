import unittest

import numpy as np
import rtm_repair_memodaydory_drylark as t


class NoLeak(unittest.TestCase):
    def test_plans(self):
        p = t.d.norm(np.random.default_rng(86104).random((5, 9, 4)))
        a, b, v = t.optimal(p, "different")
        self.assertTrue((a[:, None] != b).all())
        self.assertTrue((t.optimal(p, "risk")[2] <= v + 1.0e-12).all())

    def test_integration(self):
        rng = np.random.default_rng(86105)
        v = t.evaluate([t.d.sample(rng, e) for e in t.d.TEST])
        self.assertEqual(v["different"][-1], 0.0)
        for a in v.values():
            self.assertAlmostEqual(a[6], 9 * a[2] + 0.25 * a[4] + a[5])
