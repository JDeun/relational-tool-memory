import unittest

import numpy as np
import rtm_repair_memodaydory_duskyrail as a
import torch


class Test(unittest.TestCase):
    def test_read(self):
        rng = np.random.default_rng(115399001)
        s = a.b.vec(rng.normal(size=(256, 4, 3, 2)))
        q, k = a.b.vec(rng.normal(size=(2, 256, 4, 3)))
        q[::5] = 0
        delta = a.b.vec(rng.normal(size=(256, 4, 2)))
        delta[::3] *= 1e-7
        delta[1::7] = 0
        code = np.arange(256)
        live, bak, got, _ = a.write(s, q, k, delta, code)
        ref = s + a.w.outer(k, delta)
        np.testing.assert_array_equal(got, code)
        torch.testing.assert_close(
            a.w.read(live, q), a.w.read(ref, q), atol=1.0e-10, rtol=0
        )
        a.undo(live, q, bak)
        torch.testing.assert_close(live, ref, atol=1e-10, rtol=0)
