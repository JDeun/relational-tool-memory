import unittest

import numpy as np
import rtm_repair_memodaydory_ivorylark as a
import torch


class Test(unittest.TestCase):
    def test_read(self):
        rng = np.random.default_rng(116599001)
        s = a.b.vec(rng.normal(size=(256, 4, 3, 2)))
        q, k = a.b.vec(rng.normal(size=(2, 256, 4, 3)))
        q[::5] = 0
        delta = a.b.vec(rng.normal(size=(256, 4, 2)))
        delta[::3] *= 1e-7
        delta[1::7] = 0
        code = np.arange(256)
        for i in range(0, 256, 16):
            self.check(
                s[i : i + 16],
                q[i : i + 16],
                k[i : i + 16],
                delta[i : i + 16],
                code[i : i + 16],
            )
        self.check(s[:16], q[:16], k[:16], delta[:16], np.full(16, 255))

    def check(self, s, q, k, delta, code):
        live, bak, got, _ = a.write(s, q, k, delta, code)
        ref = s + a.w.outer(k, delta)
        np.testing.assert_array_equal(got, code)
        torch.testing.assert_close(
            a.w.read(live, q), a.w.read(ref, q), atol=1.0e-10, rtol=0
        )
        a.undo(live, bak)
        self.assertTrue(torch.equal(live, ref))
