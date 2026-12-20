import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_structured as s
import torch


class StructuredTest(unittest.TestCase):
    def test_hand_calculation(self):
        base = np.array(s.INIT)
        m = base[:4]
        t, v = base[4:].reshape(-1, 2).T
        # Two mismatches, one prior link error among them; one checked match is wrong.
        w = m**2 * (1 - m)
        g = t * (1 - t) * v
        u = np.average(m, weights=w)
        a = np.average(t, weights=g)
        b = np.average(v, weights=g)
        x = s.evidence(np.array([[2, 2, 1, 1, 1]]), 3)
        np.testing.assert_allclose(
            s.posterior(x, torch.tensor(base).logit()).numpy()[0],
            [(1 - u) * (1 - b), u * (1 - a), u * a, (1 - u) * b],
            atol=1e-14,
            rtol=0,
        )

    def test_permutation_preserves_posterior(self):
        x = s.evidence(np.array([[3, 1, 0, 1, 1], [3, 3, 2, 0, 0], [0, 0, 0, 3, 2]]))
        w = torch.tensor(s.INIT, dtype=torch.float64).logit()
        p = s.posterior(x, w)
        q = s.posterior(x, w[[2, 0, 3, 1, 8, 9, 4, 5, 6, 7]])
        np.testing.assert_allclose(p.numpy(), q.numpy(), rtol=0, atol=1e-14)
        self.assertAlmostEqual(float(p[0, 1:3].sum()), float(p[1, 1:3].sum()))

    def test_gradients(self):
        x = s.evidence(np.array([[5, 2, 1, 7, 1], [3, 2, 2, 0, 0]]))
        w = torch.tensor(s.INIT, dtype=torch.float64).logit().requires_grad_()
        self.assertTrue(
            torch.autograd.gradcheck(lambda v: s.posterior(x, v), w, fast_mode=True)
        )
