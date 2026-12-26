import unittest

import rtm_repair_memodaydory_cypress as cy
import torch


class Cypress(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = cy.t.make(1745295)
        cls.w = torch.arange(12, dtype=cy.DT).reshape(2, 6) / 11
        cls.tokens = torch.tensor((4, 6))

    def test_readback(self):
        init = cy.ash.initial(self.s, 2)
        w = self.w.clone().requires_grad_()
        h, (c, d) = cy.step(self.s, (init, init), self.tokens, w)
        torch.testing.assert_close(h[:, :6], w)
        self.assertTrue((h[:, 6:] == 0).all())
        torch.testing.assert_close(c[-1].state[:, 3], d[-1].state[:, 3])
        torch.testing.assert_close(c[-1].tail, d[-1].tail)
        torch.testing.assert_close(
            torch.autograd.grad(h.sum(), w)[0], torch.ones_like(w)
        )

    def test_vjp(self):
        writes = torch.stack([self.w, self.w * 0, -self.w]).requires_grad_()
        x, state = cy.trace(self.s, writes)
        y, dstate = cy.trace(self.s, writes, True)
        torch.testing.assert_close(x, y, rtol=0, atol=cy.TOL)
        torch.testing.assert_close(state, dstate, rtol=0, atol=cy.TOL)
        a = torch.autograd.grad(x[:, -1].sum(), writes)[0]
        b = torch.autograd.grad(y[:, -1].sum(), writes)[0]
        torch.testing.assert_close(a, b)
        self.assertGreater(float(a[0].abs().max()), 1e-12)

    def test_no_carry(self):
        writes = torch.stack([self.w, self.w * 0, self.w * 0])
        x, _ = cy.trace(self.s, writes, carry=0)
        torch.testing.assert_close(x[:, 1:], torch.zeros_like(x[:, 1:]))

    def test_zero_axis(self):
        with self.assertRaises(ArithmeticError):
            cy.patch(torch.zeros(2, 4, 3, dtype=cy.DT), self.w)

    def test_shape(self):
        with self.assertRaises(ValueError):
            cy.step(self.s, (), self.tokens, self.w[:, :3])
