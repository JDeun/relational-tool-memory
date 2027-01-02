import unittest

import numpy as np
import rtm_repair_memodaydory_limeibis as p
import torch


class Bench(unittest.TestCase):
    def test_pass(self):
        rng = np.random.default_rng(106399001)
        _, _, base, _ = p.b.i.j.r.init(106399002)
        x, _ = p.l.extended(rng, p.b.c.drawsign(rng, (16, 4)), 8)
        features = (
            rng.normal(size=(16, 11)) * 0.01,
            rng.normal(size=(16, 11)),
            rng.random((16, 11)),
        )
        hidden, a = p.forward(base, x, features, (0.0, 1, 1.0), False)
        plain, b = p.forward(base, x, features, (0.0, 1, 1.0), True)
        torch.testing.assert_close(plain, base.layer(x, 2), atol=1.0e-11, rtol=0)
        torch.testing.assert_close(hidden, plain, atol=1.0e-11, rtol=0)
        np.testing.assert_allclose(a, b, atol=1.0e-11, rtol=0)
        _, out = p.forward(base, x, features, (2.0, 1, 1.0), False)
        np.testing.assert_allclose(np.full((16, 16), 1 / 16), out, atol=1.0e-11, rtol=0)

    def test_order(self):
        self.assertEqual(len(set(p.ARMS)), 9)
        for i, seed in enumerate(p.SEEDS):
            self.assertEqual(p.order(seed, "rotated")[0], i * 4)
            self.assertEqual(p.order(seed, "full"), p.order(seed, "memory"))
        with self.assertRaises(AssertionError):
            p.validate([], [])

    def test_episode(self):
        rng = np.random.default_rng(106399003)
        _, _, base, _ = p.b.i.j.r.init(106399004)
        x, _ = p.l.extended(rng, p.b.c.drawsign(rng, (16, 4)), 8)
        D = p.b.vec(rng.normal(size=(x.shape[-1], 4)))
        params = {"pair": (0.5, 0.25), "key": (0.0, 1, 1.0), "tree": 1.0, "tab": 1.1}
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
