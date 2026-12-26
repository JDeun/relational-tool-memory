import unittest

import rtm_repair_memodaydory_sodium as s
import torch


class Sodium(unittest.TestCase):
    def test_indices(self):
        x = s.l.grid(s.RATES)
        y = x[:, 2].long()
        n, u = s.compress(x, y)
        self.assertTrue(torch.equal(n, torch.ones_like(n)))
        self.assertTrue(torch.equal(u, y))

    def test_fresh(self):
        a = s.draw(97, 1, 123)
        b = s.draw(97, 2, 123)
        self.assertEqual(a[0].sum(), 123)
        self.assertFalse(torch.equal(a[0], b[0]))
        self.assertTrue(torch.equal(s.draw(97, 1, 123)[1], a[1]))

    def test_mse(self):
        self.assertEqual(
            float(s.mse(torch.tensor([0.5]), torch.tensor([4]), torch.tensor([2]))),
            0.75,
        )

    def test_passive(self):
        x = s.l.grid()
        y = s.without_controls(x)
        self.assertTrue(torch.equal(y[:, 3:5], torch.zeros_like(x[:, 3:5])))
        self.assertTrue(bool((x[:, 3:5].abs() == 1).all()))

    def test_read(self):
        t = s.l.context(15)[0]
        x = s.l.features(s.l.grid()[:4], True)
        for fam in ("internal", "linear", "nonlinear", "output"):
            w = s.initialize(13, True, fam).requires_grad_()
            s.predict(t, x, w, fam).sum().backward()
            self.assertGreater(float(w.grad[:-1].abs().max()), 0)
