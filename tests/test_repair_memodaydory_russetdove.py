import unittest

import numpy as np
import rtm_repair_memodaydory_russetdove as m
import torch


class Limit(unittest.TestCase):
    def test_bound(self):
        rng = np.random.default_rng(93399001)
        s = m.Centered.__new__(m.Centered)
        _, _, s.base, _ = m.b.i.j.r.init(93399002)
        h, y = m.b.i.j.queries(rng, 32)
        A = m.b.vec(rng.normal(size=(4, 8)))
        r = y[:, :4]
        v = s.state(h, r, A, "both")
        torch.testing.assert_close(
            s.state(h, r, A, "both", True), v, rtol=0, atol=1e-12
        )
        torch.testing.assert_close(
            s.state(h, r * 0, A, "both"), s.signal(h), rtol=0, atol=1e-12
        )
        self.assertLessEqual(float(((r @ A).tanh() * m.EPS).abs().max()), 1 / 32)
        torch.testing.assert_close(
            v, s.state(h, r, A, "input") + s.state(h, r, A, "residual") - s.signal(h)
        )
