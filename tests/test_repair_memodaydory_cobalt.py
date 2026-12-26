import unittest

import rtm_repair_memodaydory_cobalt as c
import torch


class TestCobalt(unittest.TestCase):
    def test_common(self):
        t = c.init(21, 0)
        self.assertEqual(len(t), 40)
        self.assertTrue(torch.equal(t, c.init(21, 4)))

    def test_output(self):
        x = torch.zeros(2, 11, dtype=torch.float64)
        h = torch.ones(2, 8, dtype=torch.float64)
        t = c.init(21, "output")
        self.assertEqual(len(t), 106)
        self.assertTrue(torch.equal(c.output(h, x, t), c.f.j.head(h, t)))

    def test_unknown(self):
        with self.assertRaises(ValueError):
            c.init(5, 3)

    def test_remove(self):
        x = c.f.j.features(torch.arange(2))
        a = c.g.prepare(14, 2)
        base = c.g.run(a, 0, torch.zeros(2, dtype=torch.bool), None)
        h = c.read(a, 2, x, c.init(21, 2), "matrix", "remove")
        self.assertTrue(torch.equal(h.hidden, base.hidden))

    def test_grad(self):
        x = c.f.j.features(torch.arange(2))
        a = c.g.prepare(14, 2)
        for site in c.g.SITES:
            t = c.init(21, site).requires_grad_()
            c.read(a, site, x, t).hidden.sum().backward()
            self.assertGreater(float(t.grad[:22].abs().sum()), 0)
            self.assertEqual(float(t.grad[22:].abs().sum()), 0)
