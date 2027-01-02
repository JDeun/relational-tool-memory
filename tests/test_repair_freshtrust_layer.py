"""Synthetic geometry, correction and feature-order tests for the learned readout."""

import unittest

import torch
from rtm_repair_freshtrust_layer import LearnedMemory
from rtm_repair_reliant_layer import KernelMemory


class LearnedTrust(unittest.TestCase):
    def setUp(self):
        # Aligned but different lengths, opposed, orthogonal, and cosine 3/5.
        first = [[2, 0], [2, 0], [1, 0], [1, 0]]
        second = [[1, 0], [-1, 0], [0, 1], [0.6, 0.8]]
        pos = torch.tensor([first, second], dtype=torch.double).transpose(0, 1)
        support = torch.cat([pos, -pos], dim=1)
        self.gram = (support @ support.transpose(1, 2)).repeat(16, 1, 1, 1)
        query = torch.tensor([[0.5, 0.2], [-0.4, 0.7], [0, 0]], dtype=torch.double)
        self.cross = torch.einsum("qd,cid->qci", query, support)
        self.route = torch.tensor([[0, 1], [2, 0], [3, 1]])
        self.axis = torch.tensor([1.0, 0.0, 0.0], dtype=torch.double)
        self.beta = torch.linspace(-1.0, 1.0, 20, dtype=torch.double)
        self.clean = torch.tensor([1, 1, -1, -1]).repeat(16)
        self.layer = LearnedMemory(self.gram, self.axis, self.beta)
        self.layer.replace(self.clean)

    def test_signed_reliability_and_feature_order(self):
        a = torch.tensor([1, -1, 0, 1], dtype=torch.double)
        d = torch.tensor([0.75, -0.75, 0, 0.6], dtype=torch.double)
        k = torch.tensor([1, -1, 0, 0.6], dtype=torch.double)
        torch.testing.assert_close(self.layer.agreement, a.repeat(16, 1))
        torch.testing.assert_close(self.layer.margin, d.repeat(16, 1))
        torch.testing.assert_close(self.layer.cosine, k.repeat(16, 1))
        x, u = self.layer.read(self.cross, self.route)
        features = torch.cat([x, x.sign(), x * a, x * d, x * k], -1)
        torch.testing.assert_close(u, 2 * torch.sigmoid(features @ self.beta) - 1)
        self.assertEqual(u[-1].item(), 0)
        self.assertTrue((u.abs() <= 1).all())

    def test_local_single_and_double_flip_then_restore(self):
        x, u = self.layer.read(self.cross, self.route)
        fields = (self.layer.agreement, self.layer.margin, self.layer.cosine)
        clean = [stat.clone() for stat in fields]
        receipt = self.clean.reshape(16, 4).clone()
        receipt[1, ::2] *= -1
        self.layer.replace(receipt.flatten())
        for stat, baseline in zip(fields, clean, strict=True):
            torch.testing.assert_close(stat[1], -baseline[1])
            torch.testing.assert_close(stat[2:], baseline[2:])
        changed, z = self.layer.read(self.cross, self.route)
        torch.testing.assert_close(changed[1:], x[1:])
        torch.testing.assert_close(z[1:], u[1:])
        receipt[1, 1::2] *= -1
        self.layer.replace(receipt.flatten())
        for stat, baseline in zip(fields, clean, strict=True):
            torch.testing.assert_close(stat, baseline)
        reversed_x, reversed_u = self.layer.read(self.cross, self.route)
        torch.testing.assert_close(reversed_x[0], -x[0])
        torch.testing.assert_close(reversed_u[0], -u[0])
        self.layer.replace(self.clean)
        torch.testing.assert_close(self.layer.read(self.cross, self.route), (x, u))

    def test_withholding_and_reversed_single_support(self):
        for v in (0, 1):
            receipt = self.clean.clone()
            receipt[v::2] = 0
            self.layer.replace(receipt)
            for stat in (self.layer.agreement, self.layer.margin, self.layer.cosine):
                self.assertFalse(stat.any())
            x, u = self.layer.read(self.cross, self.route)
            features = torch.cat([x, x.sign()], -1)
            torch.testing.assert_close(u, torch.tanh((features @ self.beta[:8]) / 2))
            self.layer.replace(-receipt)
            torch.testing.assert_close(
                self.layer.read(self.cross, self.route), (-x, -u)
            )

    def test_unweighted_mode_and_answer_write(self):
        baseline = KernelMemory(self.gram, self.axis)
        baseline.replace(self.clean)
        torch.testing.assert_close(self.layer.weight, baseline.weight)
        torch.testing.assert_close(
            self.layer.read(self.cross, self.route, True),
            baseline.read(self.cross, self.route, True),
            atol=0,
            rtol=0,
        )
        _, u = self.layer.read(self.cross, self.route)
        initial = torch.tensor([[0.0, 3.0, 4.0]]).repeat(3, 1)
        after, length, dot = self.layer(initial, u)
        torch.testing.assert_close(after[:, 0].double(), 0.1 * u)
        torch.testing.assert_close(length.flatten(), 0.02 * u.abs())
        torch.testing.assert_close(dot.flatten(), 0.02 * u)

    def test_tiny_or_constant_directions(self):
        gram = self.gram.clone()
        gram[:, 0] = 1
        gram[:, 1, ::2] *= 1e-7
        gram[:, 1, :, ::2] *= 1e-7
        layer = LearnedMemory(gram, self.axis, self.beta)
        layer.replace(self.clean)
        self.assertFalse(layer.cosine[:, :2].any())
        self.assertTrue(torch.isfinite(layer.cosine).all())
        self.assertFalse(layer.margin[:, 0].any())

    def test_frozen_coefficients_and_validation(self):
        beta = self.beta.clone().requires_grad_()
        layer = LearnedMemory(self.gram, self.axis, beta)
        with torch.no_grad():
            beta.zero_()
        self.assertFalse(list(layer.parameters()))
        self.assertFalse(layer.beta.requires_grad)
        self.assertEqual(layer.beta.dtype, torch.double)
        torch.testing.assert_close(layer.beta, self.beta)
        with self.assertRaises(ValueError):
            layer.read(self.cross, self.route)
        for invalid in (
            self.beta[:19],
            self.beta[None],
            torch.full((20,), float("nan")),
        ):
            with self.assertRaises(ValueError):
                LearnedMemory(self.gram, self.axis, invalid)
        with self.assertRaises(ValueError):
            layer.replace(torch.zeros_like(self.clean))
