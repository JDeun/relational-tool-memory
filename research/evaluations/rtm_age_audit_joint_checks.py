"""Verify four-state calibration against the old one-axis model."""

import unittest

import numpy as np
import rtm_age_audit_joint as j
import torch


class JointTests(unittest.TestCase):
    def setUp(self):
        self.x = torch.tensor([[0.4, 0.3], [0.3, 0.2]], dtype=torch.float64)
        self.q = torch.tensor(
            [
                [[0.1, 0.1], [0.2, 0.1], [0, 0.1], [0.2, 0.2]],
                [[0.2, 0.1], [0, 0], [0.2, 0.1], [0.4, 0]],
            ],
            dtype=torch.float64,
        )

    def test_suspect_only(self):
        w = self.x.new_tensor([[0.1], [-0.2]])
        packed = torch.cat([self.q.flatten(1)] * 2, 1) / 2
        f = j.review.direct.fit
        old = f.combine(f.masses(packed), (self.x @ w).flatten() / 16)
        torch.testing.assert_close(
            j.predict(self.q, self.x, w, "suspect"), old, rtol=0, atol=1e-14
        )
        self.assertFalse(j.tv(packed.numpy()).any())

    def test_zero_and_preservation(self):
        w = self.x.new_tensor([[1, 2, -1], [2, -3, 4]])
        z = j.update(self.q, self.x * 0, w, "joint")
        torch.testing.assert_close(z, self.q)
        p = j.update(self.q, self.x, w, "joint")
        self.assertTrue(torch.equal(p == 0, self.q == 0))
        torch.testing.assert_close(
            p[:, :, 0] * self.q[:, :, 1], p[:, :, 1] * self.q[:, :, 0]
        )
        torch.testing.assert_close(p.sum((1, 2)), self.q.new_ones(2))

    def test_gradient_and_no_future(self):
        w = self.x.new_tensor([[1, 2, -1], [2, -3, 4]], requires_grad=True)
        self.assertTrue(
            torch.autograd.gradcheck(lambda m: j.predict(self.q, self.x, m, "joint"), w)
        )
        u = j.features(np.array([0.5, -0.2]), 0.125, "joint")
        v = j.features(np.array([0.5, 0.7]), 0.125, "joint")
        a, b = (j.predict(self.q, x, w, "joint") for x in (u, v))
        self.assertEqual(a[0], b[0])
        self.assertNotEqual(a[1], b[1])
