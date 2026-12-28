import unittest

import numpy as np
import rtm_repair_memodaydory_mistypipit as a
import torch


class Projection(unittest.TestCase):
    def test_terminal(self):
        rng = np.random.default_rng(116399001)
        _, _, base, _ = a.b.i.j.r.init(116399002)
        head = a.b.vec(rng.normal(size=(8, 6)))
        maps = a.compile_maps(base, head)
        for length in (4, 8):
            x = a.b.vec(rng.normal(size=(16, length, 8)))
            args, y = a.g.a.layer_inputs(base, x)
            est, s = a.terminal(base, x, maps) if length == 8 else (None, None)
            fast, u = a.project(base, x, maps)
            ref = a.advance(x.new_zeros((16, 4, 3, 2)), args, 0, length)
            torch.testing.assert_close(
                a.out(base, x, u, ref, fast[0]), y[:, -1], rtol=0, atol=1.0e-12
            )
            if length == 8:
                torch.testing.assert_close(s, ref, atol=1.0e-12, rtol=0)
                torch.testing.assert_close(est, y[:, -1], atol=1.0e-12, rtol=0)
