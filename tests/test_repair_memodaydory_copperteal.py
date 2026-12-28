import unittest

import numpy as np
import rtm_repair_memodaydory_copperteal as p
import torch


class Bench(unittest.TestCase):
    def test_pass(self):
        rng = np.random.default_rng(115799001)
        _, _, base, _ = p.b.i.j.r.init(115799002)
        x, _ = p.l.extended(rng, p.b.c.drawsign(rng, (16, 4)), 8)
        net, _rho = p.gen.train(rng)
        dev, _obs = p.gate.data.draw(rng, p.gen.links(rng), 25, p.RATE)
        event = p.gen.start(rng, dev)
        post = p.b.e.posterior(net, event)[1]
        aux = p.fast.prepare(net)
        code, _ctx = p.fast.plan(post, dev.task, event, aux)
        vals = p.allpairs(post, dev.task, event, aux)
        np.testing.assert_allclose(
            vals,
            p.gen.d0.util.contraction(post, dev.task, net, event, False)[0],
            atol=1e-12,
            rtol=0,
        )
        for arm in ("memory", "full"):
            y, got = p.forward(base, x, code, arm)
            torch.testing.assert_close(y, base.layer(x, 2), atol=1.0e-11, rtol=0)
            np.testing.assert_array_equal(code, got)

    def test_order(self):
        self.assertEqual(len(set(p.ARMS)), 9)
        for i, seed in enumerate(p.SEEDS):
            self.assertEqual(p.order(seed, "rotated")[0], i * 4)
            self.assertEqual(p.order(seed, "full"), p.order(seed, "memory"))
        with self.assertRaises(AssertionError):
            p.validate([], [])

    def test_episode(self):
        rng = np.random.default_rng(115799003)
        _, _, base, _ = p.b.i.j.r.init(115799004)
        x, _ = p.l.extended(rng, p.b.c.drawsign(rng, (16, 4)), 8)
        D = p.b.vec(rng.normal(size=(x.shape[-1], 4)))
        params = {
            "eps": 0.16,
            "pair": (0.5, 0.25),
            "single": (0.5, 0.25),
            "tree": 1.0,
            "tab": 1.1,
        }
        head = p.b.vec(rng.normal(size=(x.shape[-1], 6)))
        net, rho = p.gen.train(rng)
        wires = p.gen.links(rng)
        for name in p.ARMS:
            row = p.arm_step(
                name,
                (base, head, D, params),
                net,
                rho,
                p.b.f.kernel(rho),
                wires,
                (0, 1, 2),
                rng,
                p.prepare(net, p.b.f.kernel(rho), name),
            )
            self.assertEqual(len(row[1]), 64)
