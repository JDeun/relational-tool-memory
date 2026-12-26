"""R1484. Exact stopping distribution, zero correction, no lookahead and gradients."""

import unittest

import numpy as np
import rtm_trust_receipt_horizon as h
import torch


class HorizonTests(unittest.TestCase):
    def test_enumeration(self):
        z = torch.tensor(
            [[[0.3, 0.1], [-0.1, 0.4], [0.2, 0.5]]],
            dtype=torch.float64,
            requires_grad=True,
        )
        w = h.probabilities(z)
        ref = []
        wait = 1
        for k, v in enumerate(z[0].detach().numpy()):
            mass = np.exp(v / 0.25)
            den = mass.sum() + int(k < 2)
            ref.append(wait * mass / den)
            wait = wait / den
        np.testing.assert_allclose(w.detach().numpy()[0], ref, atol=1e-14, rtol=0)
        self.assertTrue(torch.autograd.gradcheck(h.probabilities, (z,)))

    def test_first_tie_and_future(self):
        v = np.random.default_rng(148401).uniform(0, 0.008, size=(7, 64, 2))
        v[0, 0] = 0.005
        v[1] = 0
        t = torch.tensor(v)
        z = h.actions(t, t * 0).numpy()
        a = h.choose(z)
        np.testing.assert_array_equal(a, h.plan.choose(v))
        np.testing.assert_array_equal(a[:2], [[0, 0], [63, 0]])
        for i, (k, _) in enumerate(a):
            z[i, k + 1 :] = 99
        np.testing.assert_array_equal(a, h.choose(z))

    def test_one_request(self):
        z = torch.tensor([[[0.0, 0.0]]], dtype=torch.float64)
        torch.testing.assert_close(h.probabilities(z), torch.full_like(z, 0.5))
