"""R1496. Gradient, additive cancellation and ablation checks for the actual scorer."""

import unittest

import rtm_trust_receipt_joint_write as joint
import torch


class Tiny:
    def read(self, q, m, swap):
        a, b = m.unbind(1)
        return q[:, 0] + a.sum(1) + 2 * b.sum(1) + (1 - 2 * int(swap)) * (a * b).sum(1)


class JointTest(unittest.TestCase):
    def test_signal(self):
        x = torch.linspace(-0.5, 0.9, 32, dtype=torch.double).reshape(4, 8)
        q = x[:, :4]
        ref = q[:, 0]
        cache = {
            k: (q, ref, q, torch.ones(4, dtype=torch.double))
            for k in (joint.query.PRIMARY, "query_permuted")
        }

        def run(w, k=joint.PRIMARY):
            return joint.read(Tiny(), cache, x, torch.arange(2), w, k)

        w = joint.initial().double().requires_grad_()
        self.assertTrue(torch.autograd.gradcheck(run, (w,)))
        torch.testing.assert_close(
            run(w), run(w, "bounded100") * 8**0.5, atol=1e-12, rtol=0
        )
        torch.testing.assert_close(
            run(w), -run(w, "joint_permuted"), atol=1e-12, rtol=0
        )
        for name in ("no_episode", "no_relation", "zero"):
            result = run(w, name)
            self.assertLessEqual(result.detach().abs().max(), 1e-10)
            self.assertLessEqual(
                torch.autograd.grad(result.sum(), w)[0].abs().max(), 1e-10
            )
        self.assertGreater(torch.autograd.grad(run(w).sum(), w)[0].norm(), 0)
        z = torch.zeros_like(w, requires_grad=True)
        self.assertLessEqual(torch.autograd.grad(run(z).sum(), z)[0].norm(), 1e-12)

    def test_additive(self):
        x = torch.randn(5, 2, 8, dtype=torch.double)
        d = joint.combine(*joint.terms(lambda t: t.sum((1, 2)), x))
        self.assertLess(d.abs().max(), 1e-10)
