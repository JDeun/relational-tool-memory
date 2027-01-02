"""Shared rotations and observation-conditioned four-state recovery."""

import unittest

import numpy as np
import rtm_trust_four_fit as fit
import rtm_trust_observed as observed
import torch


class FourTests(unittest.TestCase):
    def test_rotate(self):
        x = np.random.default_rng(1242).dirichlet(np.ones(8), (7, 2)) * 0.5
        y = np.roll(x.reshape(7, 2, 4, 2), -1, axis=2).reshape(7, 2, 8)
        for a, b in zip(
            fit.inputs(x.tolist(), "cpu"), fit.inputs(y.tolist(), "cpu"), strict=True
        ):
            expected = a.reshape(7, 4, -1).roll(-1, 1)
            torch.testing.assert_close(expected, b.reshape(7, 4, -1))

    def test_cost(self):
        rng = np.random.default_rng(1243)
        x = rng.dirichlet(np.ones(32), (128, 3, 16)).reshape(128, 3, 16, 4, 4, 2)
        d = torch.tensor(rng.uniform(-0.6, 0.6, (384, 4)))
        m = torch.tensor(x.sum(4).reshape(384, 16, 4, 2))
        predictions = fit.predict(d, m).numpy()
        w = fit.weights(d).numpy().reshape(128, 3, 4)
        z = observed.correct(x, w / 1.6)
        np.testing.assert_allclose(
            predictions, z[..., 1].sum(-1).reshape(384, 16), atol=1e-12, rtol=0
        )
        self.assertTrue(
            torch.autograd.gradcheck(fit.predict, (d[:2].requires_grad_(), m[:2]))
        )

    def test_ties(self):
        p = np.full((128, 3, 4), 0.25)
        answers = observed.choices(p)
        np.testing.assert_equal(answers["tied"], 1.0)
        np.testing.assert_equal(answers["mode"][..., 0], 1.0)
        np.testing.assert_equal(answers["stage"][..., 1:3], 1.0)
