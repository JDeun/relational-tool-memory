"""R2761. Structural checks of the fixed common gate and reference subtraction."""

import unittest

import rtm_carry_online_current_pool_reference_fit as ref
import torch


class Reference(unittest.TestCase):
    def test_average(self):
        x = torch.arange(2 * 2 * 4 * 2 * 8, dtype=torch.float64).reshape(2, 2, 4, 2, 8)
        x[..., 1, 3] = torch.tensor([[0, 1], [1, 0]])[..., None]
        a = ref.anchors(x, torch.tensor([0.75, 0.25], dtype=x.dtype))
        torch.testing.assert_close(a[0], 0.75 * x[0, 0] + 0.25 * x[1, 1])
        torch.testing.assert_close(a[1], 0.75 * x[1, 0] + 0.25 * x[0, 1])

    def test_zero_and_gradients(self):
        x = torch.zeros(9, 4, 2, 8, dtype=torch.float64)
        x[1::2, :, 1, 3] = 1
        z = torch.linspace(-1, 1, 32, dtype=x.dtype).reshape(2, 4, 4).requires_grad_()
        v = z.detach()[x[..., 1, 3].long(), torch.arange(4)].requires_grad_()
        diff = ref.offset(v, z, x)
        self.assertFalse(diff.any())
        diff.sum().backward()
        torch.testing.assert_close(z.grad.sum(0), -v.grad.sum(0))

    def test_gate_equivalence(self):
        g = torch.Generator().manual_seed(276101)

        def draw(*shape):
            return torch.randn(*shape, generator=g, dtype=torch.float64)

        x = draw(9, 4, 64, 14)
        w = draw(3, 5, 14)
        r = draw(9, 4, 4)
        torch.testing.assert_close(
            ref.gates(r.tanh(), w, x), ref.base.strength(r, w, x)
        )
        torch.testing.assert_close(
            ref.gates(r * 0, w, x), ref.base.strength(r, w[:, :1], x)
        )


if __name__ == "__main__":
    unittest.main()
