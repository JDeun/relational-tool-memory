"""R1799. Risk weights, no-write odds and gradient-path checks."""

import unittest

import numpy as np
import rtm_trust_receipt_objective as trial
import torch


class ObjectiveTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(179901)
        self.q = rng.dirichlet([1, 1], size=(4, 7)).transpose(2, 0, 1)
        self.z = rng.dirichlet(np.ones(8), size=(3, 4, 7))
        self.z[2] = (self.z[:2] * self.q[..., None]).sum(0)
        self.ctx = trial.context(self.z, self.q)

    def test_no_write_matches_direct_marginalization(self):
        p = trial.predict(self.ctx, torch.zeros(56, dtype=torch.float64))
        a = self.z[:2, ..., 1::2].sum(-1)
        for e, pred in zip(trial.tool.RATES, p.numpy(), strict=True):
            q = self.q
            expected = ((1 - e) * q * a + e * q[::-1] * a[::-1]) / (
                (1 - e) * q + e * q[::-1]
            )
            np.testing.assert_allclose(pred, expected.ravel(), rtol=0, atol=1e-12)

    def test_weighted_loss(self):
        rng = np.random.default_rng(179902)
        target = rng.integers(2, size=28)
        p = trial.predict(self.ctx, torch.linspace(-5, 5, 56))
        r = trial.RATES
        d = (p - torch.tensor(target).repeat(2)).square()
        mass = 2 * torch.where(torch.arange(56) < 28, 1 - r, r)
        torch.testing.assert_close(
            (mass * d).mean(-1), ((1 - r) * d[:, :28] + r * d[:, 28:]).mean(-1)
        )

    def test_direct_gradient(self):
        x = trial.head.encode(self.z)
        w = trial.head.initial().requires_grad_()
        s = trial.correction(None, x, w, "direct")
        torch.testing.assert_close(s, torch.zeros_like(s))
        trial.predict(self.ctx, s).mean().backward()
        self.assertGreater(float(w.grad[10:].norm()), 0)
        self.assertEqual(float(w.grad[:10].norm()), 0)

    def test_one_response(self):
        before = trial.head.encode(self.z)[:28]
        prior = trial.context(self.z, self.q)
        self.z[1] = self.z[1, ::-1].copy()
        after = trial.head.encode(self.z)[:28]
        torch.testing.assert_close(before, after)
        for x, y in zip(prior, trial.context(self.z, self.q), strict=True):
            torch.testing.assert_close(x[..., :28], y[..., :28])


class GateTests(unittest.TestCase):
    def test_extra_labels_excluded_but_mismatch_blocks(self):
        import rtm_trust_receipt_objective_score as score

        y = np.zeros((128, 7))
        matched = np.tile([True, False], 64)
        pred = np.full((len(score.NAMES), 2, 128, 7), 0.6)
        extra = np.zeros((len(score.transfer.NAMES), 2, 128, 7))
        counts = np.ones((5, 64))
        i = score.NAMES.index("internal")
        pred[i] = 0.1
        result = score.panel(pred, extra, y, 0.1, matched, counts)
        self.assertTrue(result["pass"])
        self.assertLess(result["extraLabelReferences"]["constant"]["gain"], 0.0)
        pred[i, :, ~matched] = 0.7
        self.assertFalse(score.panel(pred, extra, y, 0.1, matched, counts)["pass"])
        pred[i] = 0.1
        pred[score.NAMES.index("permuted")] = 0.1
        self.assertFalse(score.panel(pred, extra, y, 0.1, matched, counts)["pass"])
