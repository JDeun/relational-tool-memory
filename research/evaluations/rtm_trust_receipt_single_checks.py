"""Validate receipt pairing, the joint prediction and clustered reliability scoring."""

import unittest

import numpy as np
import rtm_trust_receipt_score as grade
import torch

trial = grade.trial
data = grade.data


class ReceiptChecks(unittest.TestCase):
    def test_individual_representation(self):
        rng = np.random.default_rng(1791)
        z = rng.dirichlet(np.ones(8), size=(3, 4, 7))
        x = trial.encode(z)
        z[1] = rng.dirichlet(np.ones(8), size=(4, 7))
        y = trial.encode(z)
        torch.testing.assert_close(x[:28], y[:28])
        self.assertFalse(torch.equal(x[28:], y[28:]))
        a = x[:28, :8]
        torch.testing.assert_close(
            a * a.abs(), torch.tensor((z[0] - z[2]).reshape(-1, 8))
        )
        self.assertTrue(np.isfinite(data.encode(z[0], z[0])).all())

    def test_correctable_receipts(self):
        times = np.arange(64)
        last = np.broadcast_to((times // 8) * 8, (3, 64))
        z = np.full((3, 3, 64, 4, 2), 0.125)
        w = np.full((2, 3, 64), 0.5)
        points, joint, weight = data.extract(last, z, w)
        np.testing.assert_array_equal(points[1], np.arange(7) * 8)
        self.assertEqual(joint.shape, (3, 3, 7, 8))
        self.assertEqual(weight.shape, (2, 3, 7))
        w[0, 0, 0] = 0.1
        with self.assertRaises(AssertionError):
            data.extract(last, z, w)

    def test_epoch_coverage(self):
        for epoch in trial.order().reshape(8, -1):
            torch.testing.assert_close(epoch.sort().values, torch.arange(1792))

    def test_mixed_hessian(self):
        h = torch.randn(
            (8, 8), generator=torch.Generator().manual_seed(1), dtype=torch.float64
        )

        def fn(z):
            delta = ((z[..., 0] @ h) * z[..., 1]).sum(-1)
            return torch.stack((delta / 2, -delta / 2), 1)

        torch.testing.assert_close(trial.hessian(fn), h)

    def test_zero_branch(self):
        x = torch.randn((12, 18), dtype=torch.float64)
        for k in ("direct", "nonlinear"):
            p = trial.predict(None, x, trial.initial(), k)
            torch.testing.assert_close(p, torch.full_like(p, 0.5))

    def test_ties_and_grouping(self):
        z = np.full((2, 64, 7), 0.5)
        np.testing.assert_array_equal(grade.accuracy(z), np.full(64, 0.5))
        np.testing.assert_array_equal(grade.loss(z), np.full(64, 0.25))
        z[0] = 1
        z[1] = 0
        np.testing.assert_array_equal(grade.accuracy(z), np.ones(64))
        z[:, 0] = 1 - z[:, 0]
        expected = np.zeros(64)
        expected[0] = 1
        np.testing.assert_array_equal(grade.loss(z), expected)
        self.assertFalse(grade.compare(expected, np.full((3, 64), 1))["better"])
