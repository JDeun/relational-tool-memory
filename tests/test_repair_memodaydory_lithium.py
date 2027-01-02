import unittest

import rtm_repair_memodaydory_lithium as l
import torch


class Lithium(unittest.TestCase):
    def test_marker(self):
        self.assertEqual(len(l.histories()), 24)
        self.assertEqual(len(l.grid()), 144)

    def test_parity(self):
        a = l.grid((1,))
        z = a.clone()
        z[:, 1:5] *= -1
        for h in (True, False):
            self.assertTrue(
                torch.equal(l.features(z, h), l.features(a, h) * (1 if h else -1))
            )

    def test_copy(self):
        a = l.grid()
        rows = a[(a[:, 0] == 1) & (a[:, 5] == 0)]
        self.assertTrue(bool((l.features(rows, False)[:, 3] == 0).all()))
        self.assertTrue(bool((l.features(rows, False, True)[:, 3].abs() == 1).all()))

    def test_sizes(self):
        for early in (True, False):
            self.assertEqual(l.initial(4, early).numel(), 8 * l.dim(early) + 9)

    def test_grad(self):
        x = l.grid()[:3]
        s = l.context(33)
        for site in (0, 2, 4):
            t = l.initial(3, site != 4).requires_grad_()
            l.predict(s[site], l.features(x, site != 4), t).sum().backward()
            self.assertGreater(float(t.grad[:-9].abs().max()), 0)

    def test_empty(self):
        rows = l.grid()[:2]
        a = l.g.prepare(7, 2)
        y = l.run(a, rows, 0, l.initial(7, True), None, lambda t: t > 2)
        self.assertEqual(y.costs["late"], 0)
        self.assertTrue(torch.equal(y.last, torch.zeros_like(y.last)))
