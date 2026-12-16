"""Tests for conditional odds and cause error decomposition."""

import unittest

import numpy as np
import rtm_conditional_odds_fit as update
import rtm_transition_projection as projection
import torch


class ConditionalChecks(unittest.TestCase):
    def test_inactive_mass(self):
        x = torch.tensor([[[0.0, 0.0], [0.1, 0.2], [0.6, 0.1]]], dtype=torch.float64)
        score = torch.tensor([[2.0, 0.0, 0.0]], requires_grad=True)
        pred = update.forecast(x, score)
        self.assertAlmostEqual(pred.item(), 0.3)
        pred.sum().backward()
        self.assertTrue(score.grad.isfinite().all())
        self.assertEqual(score.grad[0, 0].item(), 0)

    def test_label_swap(self):
        rng = np.random.default_rng(98901)
        x = torch.tensor(rng.dirichlet(np.ones(6), 128).reshape(-1, 3, 2))
        s = torch.tensor(rng.standard_normal((128, 3)))
        torch.testing.assert_close(
            update.forecast(x, s),
            1 - update.forecast(x.flip(-1), -s),
            atol=1e-12,
            rtol=0,
        )

    def test_identical_predictions(self):
        a = np.array([[[0.25, 0.25], [0.125, 0.125], [0.125, 0.125]]])
        b = np.roll(a, 1, axis=1)
        terms = projection.decompose(a, b, np.array([[0.0, 1.0, 0.0]]), np.ones(1))
        self.assertGreater(terms["cause"][0], 0)
        for k in ["parallel", "aligned", "cross", "target"]:
            self.assertEqual(terms[k][0], 0)
