"""Synthetic checks for trust-conditioned direct readouts."""

import unittest

import numpy as np
import rtm_repair_memoparallel_direct as direct
import torch


class TestDirect(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7912)
        self.key = rng.normal(size=(8, 3, 19))
        self.trust = rng.random((8, 2))
        self.trust[:3] = [[0, 1], [0.5, 0.5], [1, 0]]
        self.mass = rng.random((8, 2))
        self.mass[0] = 0
        self.mass *= 2 / self.mass.sum()
        self.state = rng.normal(size=(8, 23))
        self.state[0] = 0

    def test_signed_interactions(self):
        key = self.key.astype(np.float32)
        x = direct.design(key, self.trust)
        self.assertEqual(x.dtype, np.float64)
        self.assertEqual(x.shape, (8, 171))
        raw, first, last = np.split(x, 3, axis=1)
        np.testing.assert_array_equal(raw, key.reshape(8, 57))
        np.testing.assert_array_equal(first[:3], raw[:3] * [[1], [0], [-1]])
        np.testing.assert_array_equal(last[:3], -first[:3])
        np.testing.assert_array_equal(direct.design(-key, self.trust), -x)

    def test_weighted_ridge_with_repeated_columns_and_zero_mass(self):
        key, trust, mass = self.key, self.trust, self.mass
        key[:, 1] = key[:, 0]
        trust[:, 0] = 0
        key[0] = 1e8
        coef = direct.ridge(key, trust, mass)
        self.assertEqual(coef.shape, (171,))
        # Check against the dual solve in the seven positive-weight rows.
        total = mass[1:].sum(1)
        x = direct.design(key[1:], trust[1:]) * np.sqrt(4 * total[:, None])
        y = 2 * (mass[1:, 0] - mass[1:, 1]) / np.sqrt(total)
        expected = x.T @ np.linalg.solve(np.eye(len(x)) + x @ x.T, y)
        np.testing.assert_allclose(coef, expected, atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            direct.ridge(key, trust, mass[:, ::-1]), -coef, atol=1e-12
        )
        scores = direct.predict(key, trust, coef)
        self.assertEqual(scores.shape, (8,))
        np.testing.assert_allclose(scores, direct.design(key, trust) @ coef)
        np.testing.assert_allclose(direct.predict(-key, trust, coef), -scores)

    def test_heads_match_design_and_budget(self):
        key, trust, h = map(torch.from_numpy, (self.key, self.trust, self.state))
        width, budget = 23, 1089
        x = direct.design(self.key, self.trust)
        for head, per_unit, args in (
            (direct.Wide, 172, ()),
            (direct.StateWide, 172 + width, (h,)),
        ):
            with self.subTest(head=head.__name__), torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(41)
                net = head(width, budget).double()
                self.assertEqual(net.rank, budget // per_unit)
                self.assertEqual(
                    sum(p.numel() for p in net.parameters()), net.rank * per_unit
                )
                logits = net(key, trust, *args)
                encoded = np.tanh(x @ net.encode.weight.detach().numpy().T)
                if args:
                    norm = np.sqrt(
                        np.maximum(1e-12, np.mean(self.state**2, axis=1, keepdims=True))
                    )
                    gate = (self.state / norm) @ net.condition.weight.detach().numpy().T
                    encoded *= 1 + 0.25 * np.tanh(gate)
                    torch.testing.assert_close(net(key, trust, 3 * h), logits)
                score = encoded @ net.output.weight.detach().numpy().T
                np.testing.assert_allclose(
                    logits.detach().numpy(), np.hstack((score, -score)), atol=1e-12
                )
                torch.testing.assert_close(net(-key, trust, *args), logits.flip(1))
                logits[:, 0].sum().backward()
                for p in net.parameters():
                    self.assertTrue(
                        torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
                    )

    def test_reject_malformed_numpy_inputs(self):
        bad_key = self.key.copy()
        bad_key[0, 0, 0] = np.nan
        for key, trust in (
            (bad_key, self.trust),
            (self.key[:, :2], self.trust),
            (self.key, self.trust[:, :1]),
            (self.key, self.trust - 0.1),
            (self.key, self.trust + 0.1),
            (self.key[:0], self.trust[:0]),
        ):
            with self.assertRaises(ValueError):
                direct.design(key, trust)
        for mass in (
            self.mass[:-1],
            -self.mass,
            self.mass * 2,
            np.full((8, 2), np.inf),
        ):
            with self.assertRaises(ValueError):
                direct.ridge(self.key, self.trust, mass)
        for coef in (np.zeros((171, 1)), np.full(171, np.nan)):
            with self.assertRaises(ValueError):
                direct.predict(self.key, self.trust, coef)

    def test_reject_malformed_head_inputs(self):
        for head, width, budget in (
            (direct.Wide, 23, 171),
            (direct.StateWide, 23, 194),
            (direct.StateWide, 0, 200),
            (direct.Wide, 23, 172.5),
        ):
            with self.assertRaises(ValueError):
                head(width, budget)
        key, trust, h = map(torch.from_numpy, (self.key, self.trust, self.state))
        net = direct.StateWide(23, 195)
        for inputs in (
            (key[:, :, :-1], trust, h),
            (key, trust[:-1], h),
            (key, trust + 0.1, h),
            (key, trust, h[:, :-1]),
            (key, trust, h * np.nan),
        ):
            with self.assertRaises(ValueError):
                net(*inputs)
