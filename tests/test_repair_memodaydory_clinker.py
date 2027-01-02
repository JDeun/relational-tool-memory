import unittest

import rtm_repair_memodaydory_clinker as c
import torch


class ClinkerTest(unittest.TestCase):
    def test_code(self):
        for bits in (4, 6):
            code = torch.arange(1 << bits, dtype=torch.uint8)
            self.assertTrue(torch.equal(c.encode(c.pair(code, bits), bits), code))
        self.assertEqual(c.encode(torch.tensor([[0.5, 0.5]]), 4).item(), 10)
        self.assertRaises(ValueError, c.levels, 7)

    def test_latent_switch(self):
        table = c.p.first((0,))
        post = torch.eye(4, dtype=torch.double)
        mat = c.matrix(post[:, None, :], table)[:, 0]
        self.assertEqual(mat[0, 0, 1].item(), 6 / 16)
        self.assertEqual(mat[1, 0, 1].item(), 7 / 16)
        self.assertEqual(mat[2, 0, 1].item(), 1)
        self.assertEqual(mat[2, 1, 1].item(), 0)
        self.assertEqual(mat[3, 1, 1].item(), 0.75)
        self.assertTrue(torch.equal(mat.sum(2), torch.ones(4, 4, dtype=torch.double)))

    def test_both(self):
        pi = torch.arange(1, 9, dtype=torch.double)[None, None] / 36
        joint = c.matrix(pi, c.p.first((0, 1)))
        t = pi.view(1, 1, 2, 2, 2)
        for mode in (0, 1):
            single = c.matrix(t.sum(4 - mode).flatten(2), c.p.first((mode,)))
            torch.testing.assert_close(
                joint.unflatten(-1, (2, 2)).sum(4 - mode), single
            )

    def test_order(self):
        z = torch.ones(2, 8)
        cue = torch.zeros(2, 3, 8)
        for key, i in c.POSITIONS.items():
            out = c.layout(cue, z, key)
            self.assertTrue(torch.equal(out[:, i], z))
            self.assertTrue(torch.equal(out.sum(1), z))

    def test_isolation(self):
        env = c.p.world(12, 0)
        data = c.scenes(12, 0, env)
        a, b = data.values()
        self.assertEqual(a.x.shape, (128, 20, 8))
        self.assertTrue(torch.equal(a.displayed, b.displayed))
        self.assertTrue(torch.equal(a.errors[::2], a.errors[1::2]))
        g = env.states[a.tools, -1, 0].bool()
        self.assertTrue(torch.equal(a.errors[g, 0], a.errors[g, 1]))
        self.assertTrue(
            torch.equal(a.forced.double(), a.displayed * (1 - 2 * a.errors))
        )

    def test_slot_gradient(self):
        net = c.w.fit.network(14)
        a = torch.arange(32, dtype=torch.double).view(4, 8) / 31
        d = c.Features(a[:, :2], a * 0.8, a[:, None].expand(-1, 3, -1), a, a.flip(1))
        for key in c.POSITIONS:
            theta = c.p.ch.prior(2).requires_grad_()
            y = c.predict(net, d, theta + 0.01, key)
            y.sum().backward()
            self.assertGreater(theta.grad[:32].abs().sum().item(), 0)
