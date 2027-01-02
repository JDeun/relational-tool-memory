"""Invariants of the restricted reallocation and the evidence boundary."""

import unittest

import rtm_age_audit_cause as study
import torch


class CauseChecks(unittest.TestCase):
    def setUp(self):
        gen = torch.Generator().manual_seed(155601)
        z = torch.rand(3, 64, 2, 4, 2, generator=gen, dtype=torch.float64)
        self.z = z / z.sum((-1, -2), keepdim=True)
        self.s = torch.randn(3, 64, 2, generator=gen, dtype=torch.float64)

    def test_odds(self):
        z = self.z
        new = study.update(z, self.s)
        self.assertTrue(torch.equal(new[..., [0, 3], :], z[..., [0, 3], :]))
        torch.testing.assert_close(
            new[..., 1:3, :].sum((-1, -2)), z[..., 1:3, :].sum((-1, -2))
        )
        torch.testing.assert_close(
            new / new.sum(-1, keepdim=True), z / z.sum(-1, keepdim=True)
        )
        d = new.sum(-1) / z.sum(-1)
        torch.testing.assert_close(d[..., 2] / d[..., 1], (2 * self.s.tanh()).exp())

    def test_degenerate(self):
        for groups in ([1], [2], [1, 2]):
            z = self.z.clone()
            z[..., groups, :] = 0
            z = z / z.sum((-1, -2), keepdim=True)
            s = self.s.clone().requires_grad_()
            new = study.update(z, s)
            torch.testing.assert_close(new, z)
            new[..., 1].sum().backward()
            torch.testing.assert_close(s.grad, torch.zeros_like(s))

    def test_disabled(self):
        p = self.s.sigmoid()
        pred, q = study.combine(p, self.z, torch.zeros_like(self.s))
        a = self.z[..., 1].sum(-1)
        self.assertIs(q, p)
        torch.testing.assert_close(pred, p * a + (1 - p) * a.flip(-1))

    def test_writes(self):
        answers = self.z[..., 1].sum(-1)
        x = torch.zeros(384, 8)
        episode, relation = study.train.w.query.base.INDICES
        x[100:, list(episode)] = 1
        out, _, _, _ = study.transform((x, None, self.s.sigmoid(), answers), self.z)
        self.assertTrue(torch.equal(x[:, episode], out[:, episode]))
        self.assertEqual(out[:100].count_nonzero(), 0)
        self.assertTrue((out[100:, relation[0]] > 0).all())
