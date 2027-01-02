import unittest

import numpy as np
import rtm_repair_memodaydory_reedkite as r


class Envelope(unittest.TestCase):
    def test_enclosure(self):
        rng = np.random.default_rng(104399001)
        args, _ = r.m.f.draw(104399002)
        s = r.m.f.prefix(args)[0]
        feat = r.m.features(rng.dirichlet(np.ones(22), 64), 0.86)
        lo, hi, _, _ = r.box(args, feat)
        val = r.b.vec(feat)
        for k in range(3):
            out = r.route.route(
                args, s, val, r.b.vec(rng.uniform(-1, 1, (64, 4, 1))), True, k
            )[1][:, :, 1].numpy()
            self.assertTrue(np.all((lo <= out) & (out <= hi)))
        self.assertEqual(len(np.unique(r.CORNERS, axis=0)), 16)
