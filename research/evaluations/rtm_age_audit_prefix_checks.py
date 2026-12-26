"""Causal boundary around an online confirmation, independent of its future time."""

import unittest

import rtm_age_audit_prefix as trial
import torch


class PrefixChecks(unittest.TestCase):
    def setUp(self):
        gen = torch.Generator().manual_seed(156101)
        raw = torch.rand(1, 64, 1, 4, 2, generator=gen, dtype=torch.float64)
        self.z = (
            (raw / raw.sum((-1, -2), keepdim=True)).expand(-1, -1, 2, -1, -1).clone()
        )

    def inputs(self, step):
        x = torch.zeros(1, 64, 2, 8)
        x[:, step:] = 0.25
        q = torch.zeros(1, 64, 2, 4, dtype=torch.float64)
        q[:, step:] = -0.75
        return x.reshape(-1, 8), q.reshape(-1, 4), torch.ones(1, 64, 2), self.z

    def test_future(self):
        x, q, _, _ = trial.prefix(self.inputs(20), [20])
        self.z[:, 20:] = self.z[:, 20:].flip(-2)
        a, b, _, _ = trial.prefix(self.inputs(59), [59])
        for original, later in ((x, a), (q, b)):
            self.assertTrue(torch.equal(original[:40], later[:40]))
            self.assertEqual(original[:2].count_nonzero(), 0)
        self.assertTrue((x[40:] == 0.25).all())
        self.assertTrue((q[40:] == -0.75).all())

    def test_hidden_bit_rejected(self):
        self.z[:, 2, 0] = self.z[:, 2, 0].flip(-1)
        with self.assertRaises(AssertionError):
            trial.prefix(self.inputs(20), [20])

    def test_previous_only(self):
        step = 6
        x, _, _, _ = trial.prefix(self.inputs(20), [20])
        ids = list(trial.train.w.query.base.INDICES[0])
        expected = self.z[0, step - 1, 0].sum(-1)[1:]
        torch.testing.assert_close(x[2 * step, ids[:3]], expected.float())
