import unittest

import numpy as np
import rtm_repair_memodaydory_brightknot as r
import torch


class Worker(unittest.TestCase):
    def test_branches(self):
        rng = np.random.default_rng(99799001)
        _, _, base, _ = r.b.i.j.r.init(99799002)
        x, _ = r.l.extended(rng, r.b.c.drawsign(rng, (16, 4)), 8)
        cue = r.b.vec(r.b.c.drawsign(rng, (16, 4)))
        rel = r.b.vec(rng.uniform(-0.81, 0.81, (16, 4)))
        plain = base.layer(x, 2)
        old = r.forward(base, x, cue, rel, "full")[1]
        for key in ("direct", "short", "gate", "gate_direct"):
            y, s = r.forward(base, x, cue, rel, key)
            torch.testing.assert_close(s, old, atol=1e-11, rtol=0)
            torch.testing.assert_close(y, plain, atol=1e-11, rtol=0)

    def test_order(self):
        self.assertEqual(len(set(r.ARMS)), 9)
        with self.assertRaises(AssertionError):
            r.validate([], [])

    def test_action(self):
        rng = np.random.default_rng(99799003)
        net, rho = r.gen.train(rng)
        v, obs = r.gen.draw(rng, 16, r.gen.links(rng), 0)
        e = r.gen.start(rng, v)
        w = rng.dirichlet(np.ones(81), 16)
        tab = r.gen.tables(r.b.f.kernel(rho), w, obs)
        post = r.b.d.norm(r.b.e.posterior(net, e)[1] * tab[:, r.b.d.U])
        j = r.b.t.choose(e, r.a.contraction(post, v.task, net, e, False)[0])
        np.testing.assert_array_equal(r.b.actions(net, e, v, tab), j)
