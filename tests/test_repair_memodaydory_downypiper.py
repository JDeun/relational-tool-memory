import unittest

import numpy as np
import rtm_repair_memodaydory_downypiper as a
import torch


class Test(unittest.TestCase):
    def test_factorial(self):
        rng = np.random.default_rng(119399001)
        _, _, base, _ = a.b.i.j.r.init(119399002)
        head = a.b.vec(rng.normal(size=(8, 6)))
        x = a.b.vec(rng.normal(size=(16, 8, 8)))
        p = a.Prefix(base, head)
        for i in range(4):
            if i == 1:
                x[:, :7] = x[:1, :7].clone()
            if i == 3:
                x[:, 0] *= -1
            s, q, u = p.project(x, True)
            y, ref = a.last.terminal(base, x, p.maps)
            torch.testing.assert_close(s, ref, rtol=0, atol=1.0e-11)
            torch.testing.assert_close(
                a.last.out(base, x, u, s, q), y, rtol=0, atol=1.0e-11
            )
        self.assertEqual(p.c.tolist(), [2, 1, 1, 1, 190, 118, 0])
