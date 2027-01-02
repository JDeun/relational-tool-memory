import unittest

import numpy as np
import rtm_repair_memodaydory_opalswift as r
import torch


class Terminal(unittest.TestCase):
    def test_last(self):
        rng = np.random.default_rng(99399001)
        _, _, base, _ = r.b.i.j.r.init(99399002)
        x, _ = r.l.extended(rng, r.t.c.drawsign(rng, (7, 4)), 8)
        args, _plain = r.t.a.layer_inputs(base, x)
        for v in (0.0, -0.999, 0.37, 1.0):
            mu = torch.full((7, 4), v, dtype=x.dtype)
            y, _s, u, _a, d, _ = r.t.late.relay(args, mu, 0.25)
            for ext in (False, True):
                vals, amp, _ = r.terminal(args, mu, ext)
                torch.testing.assert_close(vals, y, atol=1e-12, rtol=0)
                torch.testing.assert_close(
                    amp, r.m.amplitude(u, d).squeeze(-1), atol=1e-12, rtol=0
                )
        with self.assertRaises(ValueError):
            r.terminal(tuple(u[:, :7] for u in args), mu)

    def test_no_leak(self):
        rng = np.random.default_rng(99399003)
        _, _, base, _ = r.b.i.j.r.init(99399004)
        x, _ = r.l.extended(rng, r.t.c.drawsign(rng, (8, 4)), 8)
        args, _ = r.t.a.layer_inputs(base, x)
        mu = r.b.vec(rng.uniform(-0.9, 0.9, (8, 4)))
        y = r.terminal(args, mu)[0]
        for a in args:
            a[:, 7].zero_()
        later = r.terminal(args, mu)[0]
        self.assertTrue(torch.equal(y[:, :7], later[:, :7]))
