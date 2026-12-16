"""Verify single-event marginalization and absence of lookahead in R984."""

import unittest

import numpy as np
import rtm_transition_learning as learning
import torch


class TransitionChecks(unittest.TestCase):
    def test_future_unavailable(self):
        rng = np.random.default_rng(98401)
        pi = np.full(4, 0.25)
        x = rng.uniform(size=(3, 4, 8, 3, 2))
        z = rng.normal(size=(3, 4, 8)) * 1000
        output, ll = learning.mix(x, z, pi)
        x[:, :, 5:] = 0
        z[:, :, 5:] = 1000
        masked, ref = learning.mix(x, z, pi)
        np.testing.assert_array_equal(output[:, :5], masked[:, :5])
        np.testing.assert_array_equal(ll[:, :5], ref[:, :5])

    def test_flat_data(self):
        pi, _ = learning.train(np.full((128, 4), -500.0))
        np.testing.assert_allclose(pi, 0.25, atol=1e-13, rtol=0)

    def test_single_entry(self):
        rng = np.random.default_rng(98402)
        prior = torch.tensor([0.35, 0.65], dtype=torch.float64)
        model = learning.replay.states.budget.history.ret.rel.learn.FIXED(prior, prior)
        rows = []
        for _ in range(29):
            base = torch.tensor(rng.dirichlet(np.ones(16), 2))
            rows.append((base * torch.tensor(rng.uniform(size=(2, 16))), base, 1, None))
        case = (([model], torch.tensor([1.0], dtype=torch.float64)), rows, {})
        k = rng.dirichlet(np.ones(2), (4, 2))
        pi = rng.dirichlet(np.ones(4))
        x, z = map(np.stack, zip(*(learning.observe(case, m) for m in k), strict=True))
        mixed, ll = learning.mix(x[None], z[None], pi)
        one, logs = learning.observe(case, np.einsum("k,kij->ij", pi, k))
        np.testing.assert_allclose(mixed[0], one, rtol=0, atol=1e-12)
        np.testing.assert_allclose(ll[0], logs, rtol=0, atol=1e-12)

    def test_interpolation_bound(self):
        import rtm_transition_bound as bound

        rng = np.random.default_rng(986)
        for _ in range(12):
            z = np.exp(rng.normal(scale=0.4, size=(4, 80)))
            p = rng.uniform(size=z.shape)
            y = rng.integers(2, size=80)
            v = rng.dirichlet(np.ones(4), 4)
            base = ((y - p[0]) ** 2).mean()
            lo, hi = bound.bounds(v, z, z * p, y, base)
            w = rng.dirichlet(np.ones(4), 300) @ v
            gains = base - ((w @ (z * p) / (w @ z) - y) ** 2).mean(-1)
            self.assertGreaterEqual(hi, max(lo, gains.max()))

    def test_zero_mass_and_factor_swap(self):
        import rtm_transition_split as split

        a = np.array([[[0.6, 0.1], [0.1, 0.2], [0.0, 0.0]]])
        b = np.array([[[0.3, 0.2], [0.3, 0.2], [0.0, 0.0]]])
        p = split.split(a, b)
        self.assertAlmostEqual(p["independent"][0], 0.3)
        self.assertAlmostEqual(p["learned"][0], 0.4)
        np.testing.assert_allclose(p["conditionalOnly"], 0.4)
        loss = {k: v**2 for k, v in p.items()}
        self.assertAlmostEqual(sum(split.decompose(loss).values())[0], -0.07)
        with self.assertRaises(AssertionError):
            split.split(a, np.roll(b, 1, axis=1))
