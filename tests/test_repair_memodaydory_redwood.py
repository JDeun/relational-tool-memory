import unittest

import rtm_repair_memodaydory_redwood as r
import torch


class Redwood(unittest.TestCase):
    def setUp(self):
        self.stack = r.e.ash.t.make(1745398)
        y = torch.zeros(9 * 2187, 5, dtype=r.e.DT)
        y[:, 1:] = 0.25
        self.rows = r.e.batches(1745399, y, 1)[0]
        self.params = [v.requires_grad_() for v in r.e.parameters(1745397)]

    def test_grad(self):
        args = (self.params, self.stack, self.rows)
        a = r.matrix_loss(*args)
        b = r.matrix_loss(*args, exact=True)
        g = torch.autograd.grad(a, self.params)
        h = torch.autograd.grad(b, self.params)
        torch.testing.assert_close((a, g), (b, h), atol=1e-10, rtol=0)
        self.assertTrue(all(v.norm().item() > 0 for v in g))

    def test_no_history(self):
        args = (self.params, self.stack, self.rows)
        torch.testing.assert_close(
            r.matrix_loss(*args, carry=0), r.e.loss(*args, "direct"), atol=1e-10, rtol=0
        )
