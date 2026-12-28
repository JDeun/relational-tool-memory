import unittest

import numpy as np
import rtm_repair_memodaydory_whitecedar as m
import torch


class OneState(unittest.TestCase):
    def test_prefix(self):
        rng = np.random.default_rng(96599001)
        _, _, base, _ = m.b.i.j.r.init(96599002)
        x, _ = m.extended(rng, m.b.c.drawsign(rng, (8, 4)), 16)
        r = m.b.vec(rng.uniform(-1, 1, (8, 4)))
        for lam in (0, 1):
            result, (s, u, a, log) = m.layer(base, x, r, lam, trace=True)
            prefix = m.layer(base, x[:, :7], r, lam)[0]
            torch.testing.assert_close(result[:, :7], prefix, rtol=0, atol=1e-12)
            ref, (s0, _u0, _a0, check) = m.layer(
                base, x, r, lam, "external", trace=True
            )
            torch.testing.assert_close(result, ref, rtol=0, atol=1e-12)
            torch.testing.assert_close(s - s0, m.w.outer(u, a), rtol=0, atol=1e-12)
            torch.testing.assert_close(
                torch.stack(log), torch.stack(check), rtol=0, atol=1e-12
            )

    def test_null(self):
        x = torch.ones(2, 4, 3, dtype=torch.float64)
        self.assertFalse(bool(m.along(x, x * 0).any()))
