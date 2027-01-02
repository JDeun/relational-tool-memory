import unittest

import numpy as np
import rtm_repair_memodaydory_cedarpipit as p
import torch


class Bench(unittest.TestCase):
    def test_pass(self):
        rng = np.random.default_rng(117199001)
        _, _, base, _ = p.b.i.j.r.init(117199002)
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
        head = p.b.vec(rng.normal(size=(x.shape[-1], 6)))
        maps = p.trial.mid.last.compile_maps(base, head)
        for arm in ("memory", "full"):
            y, got = p.forward(base, head, x, maps, code, arm)
            self.assertTrue(torch.equal(y, (base.layer(x, 2)[:, -1] @ head).sign()))
            np.testing.assert_array_equal(p.trial.early.canonical(code), got)

    def test_order(self):
        self.assertEqual(len(set(p.ARMS)), 9)
        for i, seed in enumerate(p.SEEDS):
            self.assertEqual(p.order(seed, "rotated")[0], i * 4)
            self.assertEqual(p.order(seed, "full"), p.order(seed, "memory"))
        with self.assertRaises(AssertionError):
            p.validate([], [])

    def test_episode(self):
        rng = np.random.default_rng(117199003)
        _, _, base, _ = p.b.i.j.r.init(117199004)
        x, _ = p.l.extended(rng, p.b.c.drawsign(rng, (16, 4)), 8)
        D = p.b.vec(rng.normal(size=(x.shape[-1], 4)))
        params = {
            "eps": 0.16,
            "pair": (0.5, 0.25),
            "single": (0.5, 0.25),
            "tree": 1.0,
            "tab": 1.1,
            "redraw": False,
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
                p.prepare(net, p.b.f.kernel(rho), name, base, head),
            )
            self.assertEqual(len(row[1]), 64)
