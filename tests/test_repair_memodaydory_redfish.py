import unittest

import rtm_repair_memodaydory_redfish as r
import torch


class Projection(unittest.TestCase):
    def test_seeds(self):
        with self.assertRaises(ValueError):
            r.audit([2208891, 2208895])
        self.assertEqual(len(r.audit([2208890])), 1)

    def test_invariant(self):
        self.assertEqual(r.POOLS.sum(0).tolist(), [4] * 6)
        v = torch.arange(96, dtype=r.t.DT).reshape(24, 4) ** 3
        z = r.project(v)
        self.assertTrue(torch.equal(z, r.project(z)))
        self.assertTrue(torch.equal(z[:, :2], -z[:, 2:]))
        self.assertTrue(torch.equal(z[::2], -z[1::2]))
        self.assertTrue(
            torch.equal(z.reshape(6, 2, 2, 4).flip((0, 1)), -z.reshape(6, 2, 2, 4))
        )

    def test_cut(self):
        target = r.ALIGN * torch.where(r.INDEX >= 2, 1, -1)[:, None]
        data = r.b.Trials(torch.arange(96), target.flatten(), None)
        n, cut, out = r.monotone(data)
        self.assertEqual((n, cut), (96, 2))
        self.assertTrue(torch.equal(out, target))

    def test_separation(self):
        test = r.generate(3901061, 17, True, True)
        with self.assertRaises(ValueError):
            r.monotone(test)
        self.assertIsNone(r.generate(3901062, 5, False, False).world)

    def test_gradient(self):
        v = torch.linspace(-1, 1, 96, dtype=r.t.DT, requires_grad=True)
        g = torch.autograd.grad((r.project(v.reshape(24, 4)) * r.ALIGN).sum(), v)[0]
        self.assertTrue(torch.equal(g, r.ALIGN.flatten()))
