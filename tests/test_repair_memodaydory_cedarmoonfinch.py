import unittest

import rtm_repair_memodaydory_cedarmoonfinch as r
import torch


class Decision(unittest.TestCase):
    def test_zero_mass(self):
        init = [torch.ones(shape, dtype=torch.float64) for shape in r.SHAPES]
        z = (
            r.np.zeros((2, 160, 8)),
            r.np.full((1, 160, 1), 1 / 160),
            r.np.array([0.5, 0.51]),
        )
        for tag in r.MODES:
            self.assertEqual(r.choose(z, [init] * 4, tag), 1)

    def test_run(self):
        seed = 288966001
        w, _ = r.f.develop(seed + 30000, 1)
        models = r.m.fit(seed + 50000, 1)
        heads, y = r.learn(seed + 60000, models[1], 1)
        self.assertEqual(r.np.shape(y), (8, 2))
        self.assertEqual(len(heads), 4)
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
