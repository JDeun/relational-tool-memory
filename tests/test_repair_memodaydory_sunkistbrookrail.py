import unittest

import numpy as np
import rtm_repair_memodaydory_sunkistbrookrail as r
import torch


class Interaction(unittest.TestCase):
    def test_hidden(self):
        w = torch.arange(32, dtype=torch.float64).reshape(4, 8) / 16
        u = np.array([0.1, 0.2, 0.3, 0.4])
        p = r.infer(u, u[::-1], [w, w])
        self.assertFalse(np.allclose(p["joint"], p["late"]))
        for v in p.values():
            self.assertAlmostEqual(v.sum(), 1.0)
        np.testing.assert_array_equal(p["off"], r.infer(u, u, [w, w])["joint"])

    def test_repair(self):
        seed = 287166001
        w, _ = r.f.develop(seed + 30000, 1)
        models = r.fit(seed + 50000, 1)
        model = r.b.reader(seed + 40000, w, 1)
        heads = r.learn(seed + 60000, models[1], 1)
        result = r.run(
            seed, 4, "again", True, w, model, r.lut.catalog(w), models, heads
        )
        self.assertEqual(result["scores"]["memory"], result["scores"]["direct"])
        self.assertTrue(0 <= result["joint_changed"] <= 24)
