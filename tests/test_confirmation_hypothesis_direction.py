import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_hypothesis_direction as s


class HypothesisDirection(unittest.TestCase):
    def test_match_all_six_actions(self):
        rng = np.random.default_rng(5592)
        w = rng.random((3, 32))
        phase = (np.arange(32) % 3) == 0
        base = rng.dirichlet(np.ones(6), (3, 3, 32))
        extra = rng.dirichlet(np.ones(6), (3, 3, 32))
        mu = rng.random((3, 3, 32, 1)) * 0.5
        mu[1] = 0
        base *= 1 - mu
        extra *= mu
        mean, direction, mass = s.normalize(s.phase_totals(base, extra, phase, w))
        weights = s.projected(base, extra, phase, mean, direction)
        np.testing.assert_allclose(weights[0::3], base + extra)
        np.testing.assert_allclose(weights[4], weights[3])
        np.testing.assert_allclose(mass[:, 1], 0)
        for j, sel in enumerate((~phase, phase)):
            got = np.einsum("rn,lrnk->lk", w * sel, weights) / (w * sel).sum()
            np.testing.assert_allclose(
                got, mean[j].repeat(3, axis=0), rtol=0, atol=1e-12
            )
        self.assertGreater(abs(weights[0] - weights[1]).max(), 1e-5)
        self.assertGreater(abs(weights[2] - weights[1]).max(), 1e-5)

    def test_split(self):
        x = np.ones((3, 6, 55))
        x[..., 14] = -7
        coef = np.random.default_rng(22).dirichlet(np.ones(6), 109)
        base, extra = s.split(x, coef)
        np.testing.assert_allclose(base.sum(-1), 0.5)
        np.testing.assert_allclose(extra.sum(-1), 0.5)
        x[..., 7:] = 0
        _, extra = s.split(x, coef)
        self.assertFalse(extra.any())

    def test_no_outcome_fit(self):
        with self.assertRaises(ValueError):
            s.normalize(np.zeros((2, 2, 3, 6)))
        a = np.zeros((3, 1, 2, 6))
        with self.assertRaises(ValueError):
            s.phase_totals(a, a, np.array([0, 1]), np.ones((1, 2)))

    def test_exclusion(self):
        n = len(s.NAMES)
        blocks = np.zeros((4, 2, 2, 2, 4, n))
        blocks[..., 0] = 1
        guards = np.zeros((2, 2, 2, 6, n))
        guards[..., 1] = 1
        v = {
            "blocks": blocks,
            "guards": guards,
            "means": blocks.mean(axis=(0, 1, 2, 3, 4)),
        }
        self.assertTrue(s.summarize(v)["stable"][0])
        self.assertEqual(s.summarize(v)["worse"][0][0], 40)
        blocks[..., 1:, 0] = 0
        self.assertFalse(s.summarize(v)["stable"][0])
