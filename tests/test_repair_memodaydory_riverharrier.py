import unittest

import numpy as np
import rtm_repair_memodaydory_riverharrier as r
import torch


class Memory(unittest.TestCase):
    def test_memory(self):
        rng = np.random.default_rng(982771)
        x = r.inputs(rng.normal(size=(8, 8, 4, 3)))
        p = r.init(rng)
        base = r.f.backbone(r.f.core.v.b.init(982772)[0])
        for k in (*r.MODES, "local_only", "global_only", "output", "expanded"):
            out = r.states(base, x, p, k)
            self.assertEqual(tuple(r.read(out[:, -1], p).shape), (8, 4))
            self.assertTrue(
                torch.equal(out[:, 4:], r.states(base, x[:, 4:], p, k, out[:, 3]))
            )
            if k == "write":
                initial = out
            if k == "expanded":
                self.assertTrue(torch.equal(out, initial))
            if k == "global_only":
                self.assertFalse(out[:, :, 1:].any())
            if k == "local_only":
                self.assertFalse(out[:, :, :1].any())
