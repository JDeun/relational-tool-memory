import unittest

import numpy as np
import rtm_repair_memodaydory_ochretanager as r


class Factors(unittest.TestCase):
    def test_marginals(self):
        rng = np.random.default_rng(99199001)
        w = rng.dirichlet(np.ones(81), 16)
        c = r.c.drawsign(rng, (16, 4)).astype(int)
        t = r.t.tables(r.b.f.kernel(0.74), w, c)
        mu = 0.74 * (w @ r.b.f.R) * c
        np.testing.assert_allclose(t @ r.b.f.S, mu, atol=1e-13, rtol=0)
        np.testing.assert_allclose(r.tilt(t, mu, mu), t, atol=1e-13, rtol=0)
        after = r.tilt(t, mu, -mu)
        other = r.tilt(after, -mu, mu)
        np.testing.assert_allclose(other, t, atol=1e-13, rtol=0)
        for vals in (t, after):
            assert np.all(vals > 0)
        ratio = after / t
        np.testing.assert_allclose(
            ratio[:, 0] * ratio[:, 3], ratio[:, 1] * ratio[:, 2], rtol=1e-12
        )

    def test_no_feedback(self):
        rng = np.random.default_rng(99199002)
        _, _, base, _ = r.b.i.j.r.init(99199003)
        x, _ = r.t.l.extended(rng, r.c.drawsign(rng, (16, 4)), 8)
        args, _ = r.t.a.layer_inputs(base, x)
        mu = r.b.vec(rng.uniform(-0.8, 0.8, (16, 4)))
        _, _, u, _, d, _ = r.t.late.relay(args, mu, 0)
        out = r.t.late.m.amplitude(u, d).squeeze(-1)
        np.testing.assert_allclose(mu.numpy(), out.numpy(), atol=1e-13, rtol=0)
