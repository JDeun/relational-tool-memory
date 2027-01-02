import unittest
from math import comb

import numpy as np
import rtm_carry_online_budget_confirmation_source_hazard_fit as m


class HazardFit(unittest.TestCase):
    def test_seed_order_and_supervision(self):
        probs = (0.15, 0.22)
        draw = m.draw(17, probs)
        rng = np.random.default_rng([5624, 32768, 17])
        expected = []
        for n in (1, 2, 8):
            label = rng.integers(2, size=32768)
            t = rng.binomial(n, np.asarray(probs)[label])
            for k in range(n + 1):
                expected.append([((t == k) & (label == bit)).sum() for bit in (0, 1)])
        np.testing.assert_array_equal(draw, expected)
        w, y = m.supervision(draw[None])
        np.testing.assert_allclose(w.sum(1), 1)
        np.testing.assert_allclose(w[0, :14] * y[0, :14], draw[:, 1] / (32768 * 9))
        np.testing.assert_array_equal(w[0, :14], w[0, -14:])
        draw[0, 0] += 1
        with self.assertRaises(ValueError):
            m.supervision(draw[None])

    def test_logistic_gradient_and_zero_intercept(self):
        x = np.array([[[2.0, 1.0], [1.0, 3.0]]])
        w = np.array([[0.25, 0.75]])
        y = np.array([[0.65, 0.3]])
        beta = np.array([[0.5, -0.25]])
        _, grad = m.objective(x, w, y, beta)
        for j in range(2):
            h = np.eye(2)[j] * 1e-5
            left, _ = m.objective(x, w, y, beta - h)
            right, _ = m.objective(x, w, y, beta + h)
            self.assertAlmostEqual(grad[0, j], ((right - left) / 2e-5)[0], places=9)
        val, grad = m.objective(x, w, y, 1e7 * beta)
        self.assertTrue(np.isfinite(val).all() and np.isfinite(grad).all())
        b, _, _ = m.solve(x, w, y)
        np.testing.assert_allclose(m.sigmoid(m.mv(x, b)), y, atol=1e-6)
        b, _, _ = m.solve(0 * x, w, y)
        np.testing.assert_array_equal(b, 0.0)

    def test_exact_risk_and_tails(self):
        probs = (0.15, 0.22)
        for n in m.LENGTHS:
            mass, truth = m.population(n, probs)
            raw = np.array(
                [
                    [comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n + 1)]
                    for p in probs
                ]
            )
            np.testing.assert_allclose(mass, raw.mean(0), atol=1e-14)
            np.testing.assert_allclose(
                m.sigmoid(truth), raw[1] / raw.sum(0), atol=1e-14
            )
            exact = m.score(truth, mass, truth)
            np.testing.assert_allclose(exact[1:], 0.0, atol=1e-14)
            prior = m.score(np.zeros_like(truth), mass, truth)
            self.assertAlmostEqual(prior[0], 0.25)
            self.assertAlmostEqual(prior[1], 0.25 - exact[0])
            self.assertGreaterEqual(prior[2], 0.0)

    def test_event_order_and_no_prior_label_at_inference(self):
        draws = np.stack([m.draw(i, (0.14, 0.20)) for i in (0, 1)])
        w, y = m.supervision(draws)
        term, diag = m.fit(np.tile(np.eye(2) / 16, (3, 1, 1)), w, y)
        self.assertTrue((term[..., 0] > 0).all() and (term[..., 1] < 0).all())
        self.assertLess(diag[:, 3:5].max(), m.fit0.LIMIT)
        terms = np.zeros((2, 8, 5, 3, 2))
        terms[:, 0] = term[:, None]
        hazards, scores = m.evaluate(terms, (0.14, 0.20))
        moved, _ = m.evaluate(terms, (0.20, 0.25))
        np.testing.assert_array_equal(hazards, moved)
        self.assertEqual(hazards.shape, (2, 8, 5, 3, 332))
        np.testing.assert_array_equal(hazards[..., 0], 0.1625)
        np.testing.assert_array_equal(hazards[:, -1], 0.1625)
        self.assertTrue((scores[:, 1:, 0, 0] < 0.25).all())
        i = m.KEYS.index((64, 10))
        expected = 0.125 + 0.075 * m.sigmoid(10 * term[..., 0] + 54 * term[..., 1])
        np.testing.assert_allclose(hazards[:, 0, 0, :, i], expected)

    def test_failure_and_strict_paired_gates(self):
        scores = np.full((4, 4, 8, 3), 0.1)
        scores[:, 1:, 0] = 0.05
        scores[0, 1, m.DIRECT] = 0.05
        scores[1, 3, -1] = 0.04
        flags = m.gates(scores, np.array([False, False, True, False]))
        np.testing.assert_array_equal(flags[:, -1], [False, False, False, True])
        np.testing.assert_array_equal(flags[2], False)


if __name__ == "__main__":
    unittest.main()
