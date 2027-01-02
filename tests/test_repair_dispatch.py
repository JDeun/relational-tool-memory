"""Test address order, ledger updates and end-to-end reward integration."""

import unittest

import numpy as np
import rtm_repair_dispatch_data as data
import rtm_repair_dispatch_layer as layer
import rtm_repair_dispatch_policy as policy
import rtm_repair_dispatch_score as grade
import rtm_repair_dispatch_verify as check
import torch


class Dispatch(unittest.TestCase):
    def test_update_recomputes_both_counters(self):
        f = np.zeros((17, 21))
        f[8, 20] = 0.5
        m = layer.PairMemory(f)
        a = torch.ones(4, 37, 2, dtype=torch.int8)
        a[:, :8, 1] = -1
        a[:, -1, 1] = -1
        m.load(a, torch.tensor([0, 1, 0, 1]), torch.tensor([0.3, 0.3, 0.5, 0.5]))
        torch.testing.assert_close(m(False), a[:, -1])
        expected = torch.tensor([[1, 1], [-1, -1], [1, -1], [1, -1]], dtype=torch.int8)
        torch.testing.assert_close(m(), expected)
        for t in [0, 19]:
            m.replace(t, a[:, t].flip(1) * torch.tensor([1, -1]))
            torch.testing.assert_close(m(), a[:, -1])
            m.replace(t, a[:, t])
            torch.testing.assert_close(m(), expected)
        m.replace(36, torch.ones_like(a[:, 36]))
        self.assertTrue((m() == 1).all())
        m.replace(36, a[:, 36])
        torch.testing.assert_close(m(), expected)
        with self.assertRaises(ValueError):
            m.replace(37, a[:, 0])

    def test_all_magnitudes_and_strong_assignments(self):
        rng = np.random.default_rng(11)
        f = rng.uniform(size=(17, 21))
        f[:, 10] = 0.0
        i, j, s, h = np.indices((17, 21, 4, 2)).reshape(4, -1)
        x = np.ones((len(i), 37, 2), dtype=np.int8)
        x[:, :16, 1] = np.where(np.arange(16) < i[:, None], 1, -1)
        x[:, 16:36, 1] = np.where(np.arange(20) < j[:, None], 1, -1)
        x[:, -1] = data.SIGNS[s]
        z = rng.uniform(size=len(i))
        m = layer.PairMemory(f)
        m.load(*(torch.from_numpy(r) for r in (x, h, z)))
        expected = data.SIGNS[s].copy()
        change = (z < f[i, j]) & ((j - 10) * expected.prod(-1) < 0)
        expected[change, 1 - h[change]] *= -1
        np.testing.assert_array_equal(m().numpy(), expected)
        np.testing.assert_array_equal(m.counts.numpy(), np.stack([i, j], axis=1))

    def test_linear_write_matches_local_derivative(self):
        g = np.random.default_rng(1).normal(size=(48, 2, 2, 16))
        y = np.arange(48) % 2
        coef, _ = layer.fit(g, y)
        adapter = layer.StatusAdapter(coef, 0.01)
        w = adapter(torch.from_numpy(data.SIGNS)).numpy()
        np.testing.assert_allclose(np.linalg.norm(w, axis=-1), 0.01, atol=1e-8)
        raw = np.einsum("noid,sid->nos", g, w)
        values = np.stack([raw, np.zeros_like(raw)], axis=-1)
        np.testing.assert_allclose(
            policy.internal(values), policy.tangent(g, adapter.unit.numpy()), atol=1e-12
        )
        np.testing.assert_allclose(w[:, ::-1], w[policy.SWAP])
        with self.assertRaises(ValueError):
            layer.fit(g * 0, y)

    def test_canonical_pair_order(self):
        y = np.zeros((48, 2, 4, 2))
        y[:, 0, :, 0] = data.SIGNS[:, 0]
        y[:, 1, :, 0] = data.SIGNS[:, 1]
        z = policy.internal(y)
        np.testing.assert_array_equal(z, policy.route(np.ones(48)))
        np.testing.assert_array_equal(z[:, policy.SWAP], policy.route(-np.ones(48)))
        self.assertTrue(np.all(policy.route(np.zeros(48))[:, 1:3] == 0))

    def test_synthetic_grading(self):
        rng = np.random.default_rng(30)
        f = rng.uniform(size=(17, 21))
        f[:, 10] = 0
        ring = np.repeat(np.arange(6), 8)
        pairs = np.stack([ring, (ring + 1) % 6], axis=-1)
        a = {
            "pair": np.concatenate([pairs, 6 + pairs]),
            "outputs": np.arange(72).reshape(12, 3, 2).astype(str),
            "flip": f,
        }
        choice = rng.integers(-1, 2, size=(2, 9, 48, 4), dtype=np.int8)
        side = rng.integers(2, size=48)
        rates = grade.integrate(a, choice, side)
        np.testing.assert_allclose(
            rates, check.expected(f, choice, side), rtol=0, atol=1e-12
        )
        d = grade.screen(rates, 6 + pairs)
        self.assertEqual(d["leave"].shape, (6, 2))
        np.testing.assert_allclose(rates[:, 8, :, 1], 0.7125)

    def test_prompts(self):
        a = data.inputs()
        self.assertEqual(len(np.unique(a["prompt"])), 192)
        for row in a["prompt"]:
            left, right = [p.splitlines() for p in row]
            self.assertEqual(left[:2], right[1::-1])
            self.assertEqual(left[2:], right[2:])
            self.assertEqual(data.literal(row[0], [1, -1]).count(data.PLACE), 0)
        self.assertEqual(a["train"].shape, (48,))
        self.assertEqual(len(set(a["prompt"][48:, 0])), 48)
