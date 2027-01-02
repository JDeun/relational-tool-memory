import unittest

import numpy as np
import rtm_repair_memodaydory_sunpetrel as s
import torch


class Last(unittest.TestCase):
    def test_swap(self):
        rng = np.random.default_rng(986344)
        e = rng.normal(size=(32, 8, 4, 3))
        x, y = s.prepare(e)
        for j in range(4):
            z = np.roll(e, 1, axis=0)
            z[:, :, j] = e[:, :, j]
            a, b = s.prepare(z)
            self.assertTrue(torch.equal(a[j::4], x[j::4]))
            torch.testing.assert_close(b[j::4], y.roll(4, 0)[j::4])

    def test_explicit(self):
        rng = np.random.default_rng(986345)
        base = s.f.backbone(s.f.core.v.b.init(986346)[0])
        x, y = s.prepare(rng.normal(size=(16, 8, 4, 3)))
        p = [
            s.vec(rng.normal(0, 0.08, size=shape))
            for shape in ((24, 8), (24, 8), (8,), (8, 1), (1,))
        ]
        self.assertTrue(
            torch.equal(
                s.coefficient(base, x, y, p, "late"),
                s.coefficient(base, x, y, p, "explicit"),
            )
        )
