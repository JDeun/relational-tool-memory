import unittest

import numpy as np
import rtm_repair_memodaydory_elmvalleyowl as r
from rtm_repair_memodaydory_hazelcreektern import value as future_value


class Delayed(unittest.TestCase):
    def test_symmetry(self):
        for bits in ((0, 1), (1, 0)):
            self.assertEqual(r.direction([0.7, 0.7], bits), bits[0])
            self.assertEqual(r.direction([0.7, 0.7 + 1e-13], bits), bits[0])
            self.assertEqual(r.direction([0.7, 0.71], bits), 1)
            self.assertEqual(r.direction([0.71, 0.7], bits), 0)
        gm = np.arange(40, dtype=float).reshape(2, 10, 2)
        gm /= gm.sum()
        for flag in (0, 1):
            for pure in (False, True):
                z = r.kernel(flag, pure)
                v = future_value(z, np.stack([gm, gm[:, :, ::-1]]))
                self.assertAlmostEqual(v[0], v[1])

    def test_branch(self):
        seed = 284566001
        w, _ = r.f.develop(seed + 30000, 1)
        m = r.b.reader(seed + 40000, w, 1)
        models = r.d.fit(seed + 50000, 1)
        result = r.compare(seed, 1, "switch", False, w, m, r.lut.catalog(w), models, 17)
        self.assertEqual(len(result["intervention"]["next"]), 3)
        self.assertGreaterEqual(result["scores"]["reverse"][3], 1)
