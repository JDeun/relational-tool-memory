"""R2325–2328. Gradients, saturation, and recurrence on one mandatory review."""

import unittest

import rtm_carry_online_current_alarm_sharp as run
import torch


class Sharp(unittest.TestCase):
    def test_values_and_gradients(self):
        self.assertLess(run.check().max(), 1e-12)

    def test_survival_and_tie(self):
        z = torch.tensor(
            [[0.0, 0.0, 0.0], [-100.0, -100.0, -100.0], [100.0, 100.0, 100.0]],
            dtype=torch.double,
        )
        for k in (2, 8):
            p = torch.stack(
                [
                    run.expected(z, r.expand(3, 4), k)
                    for r in torch.eye(4, dtype=z.dtype)
                ],
                -1,
            )
            ref = z.new_tensor(
                [[0.5, 0.25, 0.125, 0.125], [0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0]]
            )
            torch.testing.assert_close(p, ref, rtol=0, atol=1e-14)

    def test_marginal_invariance(self):
        z = torch.zeros(3, dtype=torch.double, requires_grad=True)
        r = torch.ones(4, dtype=z.dtype)
        grad = torch.autograd.grad(run.expected(z, r, 8), z)[0]
        self.assertFalse(grad.any())
        with self.assertRaises(ValueError):
            run.expected(z, r[:3], 8)
