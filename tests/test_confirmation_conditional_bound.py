import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_conditional_bound as m


class ConditionalBounds(unittest.TestCase):
    def test_stage_direction_reproduction(self):
        rng = np.random.default_rng(5597)
        phi = rng.dirichlet(np.ones(m.s.D), (3, 21))
        stage = rng.random((3, 21)) > 0.5
        coeff = rng.dirichlet(np.ones(6), m.s.D)
        compact = m.compressed(phi, stage)
        want = (
            phi[..., :13] @ coeff[:13]
            + phi[..., 13:].sum(-1, keepdims=True) * coeff[13 + stage.astype(int)]
        )
        np.testing.assert_allclose(compact @ coeff, want, atol=1e-14, rtol=0)
        for j in [0, 1]:
            x = coeff.copy()
            x[13:] = coeff[13 + j]
            np.testing.assert_allclose(
                (phi @ x)[stage == j], want[stage == j], atol=1e-14, rtol=0
            )

    def test_bit_arrival(self):
        raw = np.zeros((3, 5, 55))
        raw[..., 5] = [0, 0, 1, 1, 1]
        bit = np.array([0, 1, 1, 0, 1])
        raw[..., 16] = bit * 2 - 1
        np.testing.assert_array_equal(
            m.codes(raw, bit), np.tile([0, 1, 3, 2, 3], (3, 1))
        )
        raw[1, 1, 16] = -1
        with self.assertRaises(AssertionError):
            m.codes(raw, bit)

    def test_additive_moments(self):
        h = np.eye(5)
        q = np.array([[0.5, 0, 0, 0, 0]])
        pair = h, q
        a = m.combine([(pair, pair)], 0.1, 5)
        b = m.combine([(pair,), (pair,)], 0.1, 5)
        for r in [a, b]:
            self.assertAlmostEqual(r["lower"], 0.2)
            self.assertAlmostEqual(r["upper"], 0.2)

    def test_nested(self):
        x = {"lower": [1] * 6, "upper": [2] * 6}
        m.generality({"lower": [1] * 7, "upper": [2] * 7}, {"lower": [1] * 4}, x, x)
        with self.assertRaises(AssertionError):
            m.generality({"lower": [1] * 7, "upper": [2] * 7}, {"lower": [3] * 4}, x, x)

    def test_disjoint_phase_certificates(self):
        earlier = {"lower": [0.0] * 7, "upper": [2.0] * 6 + [0.1]}
        now = {"lower": [1.0] * 6, "upper": [2.0] * 6}
        with self.assertRaises(AssertionError):
            m.generality(earlier, {"lower": [0.0] * 4}, now, now)
