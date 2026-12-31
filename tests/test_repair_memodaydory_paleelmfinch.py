import unittest

import numpy as np
import rtm_repair_memodaydory_paleelmfinch as r
import torch


class Trust(unittest.TestCase):
    def test_mirror(self):
        s = r.initial()
        np.testing.assert_allclose(r.fold(s), r.m.initial())
        coef = torch.arange(12, dtype=torch.float64).reshape(4, 3) / 12
        for i in range(1, 25):
            obs = 1.0 + np.arange(160).reshape(r.fold(s).shape) * i % 7
            ref = r.external(s, obs, 1.0, coef)
            s, _ = r.transition(s, obs, 1.0, coef)
            np.testing.assert_allclose(s, ref, atol=1e-12)
            self.assertAlmostEqual(s.sum(), 1.0)

    def test_hidden(self):
        seed = 286766001
        w, _ = r.f.develop(seed + 30000, 1)
        m = r.b.reader(seed + 40000, w, 1)
        models = r.fit(seed + 50000, 1)
        self.assertTrue(models[1][1:].abs().sum() > 0 and models[0][1:].any())
        result = r.run(seed, 3, "return", True, w, m, r.lut.catalog(w), models)
        self.assertEqual(result["scores"]["memory"], result["scores"]["direct"])
        self.assertTrue(result["same"][-1])
