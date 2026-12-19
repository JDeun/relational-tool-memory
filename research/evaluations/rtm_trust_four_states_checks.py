"""Check the exact four-state conditional probabilities and null support."""

import unittest

import numpy as np
import rtm_trust_four_states as mod


class FourTests(unittest.TestCase):
    def test_recurrence(self):
        rng = np.random.default_rng(146001)
        prob = rng.uniform(0.1, 0.9, (64, 4))
        for z in (0.0, 0.25, 1.0, 8.0):
            state = np.array([1.0, 1.0, 1.0, z])
            out = mod.combine(z, np.log(prob))
            for w, l in zip(out, prob, strict=True):
                state *= l
                state /= state.sum()
                np.testing.assert_allclose(state, w, rtol=1e-12, atol=1e-15)
            self.assertTrue(np.all((out[:, 3] == 0) == (z == 0)))
            np.testing.assert_array_equal(out[:32], mod.combine(z, np.log(prob[:32])))

    def test_swap(self):
        rng = np.random.default_rng(146002)
        p = rng.uniform(0.0, 1.0, (12, 4))
        order = [0, 2, 1, 3]
        w = mod.combine(0.3, np.log(p))
        q = mod.combine(0.3, np.log(p[:, order]))
        for k in (1, 2):
            a, c, m = mod.marginal(w, p, k)
            np.testing.assert_allclose([a, c, m], mod.marginal(q, p[:, order], 3 - k))
            np.testing.assert_allclose(m * a + (1 - m) * c, (p * w).sum(-1))

    def test_no_joint_evidence(self):
        w = mod.combine(0.0, np.array([[0.0, 0.0, 0.0, 999.0]]))
        np.testing.assert_allclose(w, [[1 / 3, 1 / 3, 1 / 3, 0.0]])
