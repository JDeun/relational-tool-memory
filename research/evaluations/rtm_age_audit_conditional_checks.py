"""Tests for paired calculations before orienting by received content."""

import unittest

import rtm_age_audit_conditional as trial
import torch


class ConditionalChecks(unittest.TestCase):
    def setUp(self):
        self.p = torch.tensor([[0.8, 0.7], [0.4, 0.3]], dtype=torch.float64)
        self.a = torch.tensor([[0.25, 0.8], [0.6, 0.7]], dtype=torch.float64)
        self.s = torch.tensor([-0.6, 0.9, 0.1, -0.4], requires_grad=True)

    def test_identity(self):
        p, a = self.p, self.a
        y, q = trial.combine(p, a, torch.zeros_like(self.s))
        self.assertIs(q, p)
        torch.testing.assert_close(y, p * a + (1 - p) * a.flip(-1))

    def test_paths(self):
        y, _ = trial.combine(self.p, self.a, self.s)
        y[0, 0].backward()
        self.assertTrue((self.s.grad[:2] > 0).all())
        self.assertTrue((self.s.grad[2:] == 0).all())

    def test_relabel(self):
        y, _ = trial.combine(self.p, self.a, self.s)
        z, _ = trial.combine(
            self.p.flip(-1), self.a.flip(-1), self.s.view(2, 2).flip(-1)
        )
        torch.testing.assert_close(y, z.flip(-1))
