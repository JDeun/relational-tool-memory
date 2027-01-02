"""R1827–28. Enumerated posterior, visibility and counterfactual cache checks."""

import unittest

import numpy as np
import rtm_trust_analog_policy as policy
import torch

trial = policy.trial


class Verify(unittest.TestCase):
    def test_toggle_cache(self):
        self.assertEqual(len(set(map(tuple, trial.MASKS))), 29)
        rng = torch.Generator().manual_seed(182701)
        a, b = torch.randn((2, 5, 72), generator=rng, dtype=torch.float64)
        for i in range(7):
            visible = trial.combine(a, b, trial.MASKS[1 + i])
            for j in range(7):
                k = trial.NEXT[i, j]
                self.assertEqual(k == 0, i == j)
                alt = visible.clone()
                sl = slice(8 * j, 8 * j + 8)
                alt[:, sl] = (a if i == j else b)[:, sl]
                self.assertTrue(torch.equal(alt, trial.combine(a, b, trial.MASKS[k])))

    def test_binomial(self):
        rng = np.random.default_rng(182702)
        shown = rng.integers(2, size=(20, 7))
        p = rng.uniform(0.02, 0.98, (20, 7))
        ref = []
        for i in range(7):
            truth = shown.copy()
            truth[:, i] = 1 - truth[:, i]
            ref.append(np.prod(np.where(truth, p, 1 - p), axis=1))
        z = np.stack(ref, 1)
        np.testing.assert_allclose(policy.odds(shown, p), z / z.sum(1, keepdims=True))

    def test_expectation(self):
        rng = np.random.default_rng(182703)
        p = rng.random((32, 7))
        r = policy.odds(rng.integers(2, size=p.shape), p)
        q = rng.dirichlet([1, 1], size=32)
        u = rng.random(q.shape)
        a, b = rng.random(32), rng.random(p.shape)
        v = (q * u**2).sum(1)
        actions = policy.choose(r, a, b, v)
        expected = (
            (a[:, None, None] * u[:, None] - b[:, :, None] * u[:, None]) ** 2
            * q[:, None]
        ).sum(-1)
        np.testing.assert_array_equal(actions[0], (expected * r).argmax(1))
        np.testing.assert_array_equal(actions[1], r.argmax(1))
        np.testing.assert_array_equal(actions[2], expected.argmax(1))
        self.assertEqual(actions[3].max(), 0)

    def test_no_signal(self):
        m = np.array([[0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]])
        r = policy.odds(1 - m, m)
        np.testing.assert_allclose(r, 1 / 7)
        a = policy.choose(r, np.zeros(1), m, np.zeros(1))
        self.assertEqual(a.max(), 0)
