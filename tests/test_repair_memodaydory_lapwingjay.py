import unittest

import numpy as np
import rtm_repair_memodaydory_lapwingjay as r


class Repair(unittest.TestCase):
    def test_patch(self):
        rng = np.random.default_rng(982988)
        x = r.t.inputs(rng.normal(size=(48, 8, 4, 3)))
        p = r.t.init(rng)
        base = r.t.f.backbone(r.t.f.core.v.b.init(982989)[0])
        for k in r.MODES:
            original = r.build(base, p, x, k)
            for pos in (0, 4, 7):
                dev = np.arange(0, 45, 2)
                y = x.clone()
                y[dev, pos, 2, 0] *= -1
                path = r.repair(base, p, original, y, k, dev, pos)
                self.assertEqual(
                    path.numpy().tobytes(), r.build(base, p, y, k).numpy().tobytes()
                )
