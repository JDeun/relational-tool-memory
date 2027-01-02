import unittest

import numpy as np
import rtm_repair_memodaydory_greyscaup as a
import torch


class Test(unittest.TestCase):
    def test_packed(self):
        rng = np.random.default_rng(118399001)
        _, _, base, _ = a.b.i.j.r.init(118399002)
        head = a.b.vec(rng.normal(size=(8, 6)))
        packed = a.Packed(base, a.last.compile_maps(base, head))
        x = a.b.vec(rng.normal(size=(16, 8, 8)))
        self.assertFalse(packed.match(x))
        x[:, :7] = x[:1, :7].clone()
        for _ in range(2):
            self.assertTrue(packed.match(x))
            out, s = packed.finish(x)
            true, ref = a.last.terminal(base, x, packed.maps)
            torch.testing.assert_close(out, true, rtol=0, atol=1.0e-11)
            torch.testing.assert_close(s, ref, rtol=0, atol=1.0e-11)
            x[:, 0] *= -1
