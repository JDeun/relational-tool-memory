import unittest

import rtm_repair_memodaydory_dawnpalmchat as r
import torch


class Decision(unittest.TestCase):
    def test_rotate(self):
        x = torch.arange(16, dtype=torch.float64).reshape(2, 8)
        y = x.flip(1)
        z = r.rotate(x, y)
        self.assertAlmostEqual(
            float(z.square().sum()), float(x.square().sum() + y.square().sum())
        )
        self.assertEqual(sum(int(r.np.prod(v)) for v in r.SHAPES), 232)

    def test_run(self):
        seed = 288766001
        w, _ = r.f.develop(seed + 30000, 1)
        models = r.m.fit(seed + 50000, 1)
        heads, y = r.learn(seed + 60000, models[1], 1)
        self.assertEqual(len(y), 8)
        result = r.run(
            seed,
            2,
            "return",
            True,
            w,
            r.b.reader(seed + 40000, w, 1),
            r.lut.catalog(w),
            models,
            heads,
        )
        self.assertEqual(result["scores"]["memory"], result["scores"]["direct"])
