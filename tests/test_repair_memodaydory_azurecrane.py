import unittest

import numpy as np
import rtm_repair_memodaydory_azurecrane as p
import torch


class Bench(unittest.TestCase):
    def test_pass(self):
        rng = np.random.default_rng(111999001)
        _, _, base, _ = p.b.i.j.r.init(111999002)
        x, _ = p.l.extended(rng, p.b.c.drawsign(rng, (16, 4)), 8)
        net, rho = p.gen.train(rng)
        dev, obs = p.gen.draw(rng, 16, p.gen.links(rng), 25)
        event = p.gen.start(rng, dev)
        signal = p.gen.signed(rng.dirichlet(np.ones(35), 16), rho, obs)
        args, _ = p.gen.fit.a.layer_inputs(base, x)
        expected = p.route.full(p.route.external(net, event, signal, args, 0.16)[0])
        for arm in ("memory", "full", "fast", "external"):
            y, (ctx, tab) = p.forward(base, x, signal, net, dev.task, event, arm, 0.16)
            torch.testing.assert_close(y, base.layer(x, 2), atol=1.0e-11, rtol=0)
            np.testing.assert_allclose(tab * 16, expected)
            if ctx is not None:
                np.testing.assert_array_equal(
                    p.route.recover(*ctx[:2])[0],
                    p.route.external(net, event, signal, args, 0.16)[0],
                )

    def test_order(self):
        self.assertEqual(len(set(p.ARMS)), 9)
        for i, seed in enumerate(p.SEEDS):
            self.assertEqual(p.order(seed, "rotated")[0], i * 4)
            self.assertEqual(p.order(seed, "full"), p.order(seed, "memory"))
        with self.assertRaises(AssertionError):
            p.validate([], [])

    def test_episode(self):
        rng = np.random.default_rng(111999003)
        _, _, base, _ = p.b.i.j.r.init(111999004)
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
                (0, 1),
                rng,
                p.gen.P @ p.b.f.kernel(rho)[15].T,
            )
            self.assertEqual(len(row[1]), 64)
