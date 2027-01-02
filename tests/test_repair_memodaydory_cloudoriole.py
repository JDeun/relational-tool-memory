import unittest

import numpy as np
import rtm_repair_memodaydory_cloudoriole as m
import torch


class Direction(unittest.TestCase):
    def test_move(self):
        rng = np.random.default_rng(96999001)
        _, _, base, _ = m.b.i.j.r.init(96999002)
        x, _y = m.l.extended(rng, m.b.c.drawsign(rng, (10, 4)), 32)
        data, _ = m.a.layer_inputs(base, x)
        r = m.b.vec(rng.uniform(-0.7, 0.7, (10, 4)))
        for lam in (0, 0.25):
            _, s, u, _a, d, log = m.relay(data, r, lam, trace=True)
            _, ref, up, ap, _dp, check = m.relay(data, r, lam, "external", True)
            torch.testing.assert_close(s - ref, m.w.outer(up, ap), atol=1e-12, rtol=0)
            torch.testing.assert_close(
                torch.stack(log), torch.stack(check), atol=1e-12, rtol=0
            )
            prefix = [t[:, :6] for t in data]
            torch.testing.assert_close(
                m.relay(data, r, lam)[0][:, :6], m.relay(prefix, r, lam)[0]
            )
            if not lam:
                torch.testing.assert_close(
                    r, m.amplitude(u, d).squeeze(-1), rtol=0, atol=1e-10
                )

    def test_zero(self):
        z = torch.zeros(1, 2, 3)
        self.assertTrue(torch.equal(m.normal(z)[..., 0], torch.ones(1, 2)))
        self.assertFalse(bool(m.amplitude(z, z).any()))
