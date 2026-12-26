import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_likelihood as m


class SourceLikelihood(unittest.TestCase):
    def test_observed_proportions_and_training_weights(self):
        draws = np.zeros((2, 15, 2), dtype=int)
        draws[:, [0, 1, 3, 6], 0] = 10
        draws[0, 1] = (0, 10)
        draws[0, 3] = (3, 7)
        w, y = m.supervision(draws)
        np.testing.assert_array_equal(w[:, :15], w[:, 30:])
        np.testing.assert_array_equal(y[0, [0, 1, 3]], [0, 1, 0.7])
        self.assertEqual(w[0, 2], 0)
        np.testing.assert_allclose(w.sum(1), 1.0)
        np.testing.assert_allclose(w[0, [0, 1, 3, 6]], 1 / 12)
        draws[1, 4] += 1
        with self.assertRaises(ValueError):
            m.supervision(draws)

    def test_gradient_and_likelihood_against_integer_labels(self):
        rng = np.random.default_rng(5620)
        x = rng.normal(size=(2, 3, 4))
        beta = rng.normal(size=(2, 4))
        w = np.tile([0.5, 0.25, 0.25], (2, 1))
        y = np.tile([0.5, 0.0, 1.0], (2, 1))
        value, g = m.objective(x, w, y, beta)
        for i in range(2):
            p = 0.5 + 0.4 / (1 + np.exp(-x[i] @ beta[i]))
            expected = -np.log([p[0], 1 - p[0], 1 - p[1], p[2]]).mean()
            self.assertAlmostEqual(value[i], expected + m.PENALTY * beta[i] @ beta[i])
        for j in range(4):
            h = 1e-5 * np.eye(4)[j]
            left, _ = m.objective(x, w, y, beta - h)
            right, _ = m.objective(x, w, y, beta + h)
            np.testing.assert_allclose(
                (right - left) / 2e-5, g[:, j], rtol=0, atol=1e-9
            )
        value, g = m.objective(x, w, y, 1e6 * beta)
        self.assertTrue(np.isfinite(value).all() and np.isfinite(g).all())

    def test_zero_start_and_known_scalar_optimum(self):
        x = np.ones((3, 2, 1))
        w = np.full((3, 2), 0.5)
        y = np.array([[0.7, 0.7], [1, 0.6], [0.2, 1]])
        b, iterations, _ = m.solve(x, w, y)
        self.assertEqual(iterations[0], 0)
        np.testing.assert_allclose(b[:, 0], [0, np.log(3), -np.log(3)], atol=2e-6)
        _, gradient = m.objective(x, w, y, b)
        self.assertLess(abs(gradient).max(), m.LIMIT)
        for i in range(3):
            single, _, _ = m.solve(x[i : i + 1], w[i : i + 1], y[i : i + 1])
            np.testing.assert_allclose(b[i], single[0], atol=1e-8)

    def test_compression_is_lossless_on_additive_vectors(self):
        rng = np.random.default_rng(5621)
        x = m.add.additive(rng.normal(size=(3, len(m.source.KEYS), 16)))
        w = np.full((2, 45), 1 / 45)
        y = rng.uniform(0.6, 0.8, size=(2, 45))
        b, diagnostics = m.fit(x, w, y)
        design = x[:, m.s.TRAIN].reshape(45, -1)
        rms = np.sqrt((design**2).sum(-1).mean())
        normalized = np.tile(design / rms, (2, 1, 1))
        loss, grad = m.objective(normalized, w, y, b)
        np.testing.assert_allclose(diagnostics[:, 0], rms)
        np.testing.assert_allclose(diagnostics[:, 2], loss, rtol=0, atol=1e-12)
        self.assertLess(np.linalg.norm(grad, axis=1).max(), m.LIMIT)
        self.assertEqual(diagnostics[:, 7].sum(), 0)
        a = m.predict(x, b, diagnostics[:, 0])
        np.testing.assert_array_equal(a[..., m.base.N == 0], 0.7)
        half = a[..., m.base.D == 1] - 0.7
        np.testing.assert_allclose(
            half, 0.5 * (a[..., m.base.D == 0] - 0.7), atol=1e-15
        )

    def test_zero_features_and_early_flip_boundary(self):
        w = np.full((2, 45), 1 / 45)
        x = np.zeros((3, len(m.source.KEYS), 2))
        b, diagnostics = m.fit(x, w, np.ones_like(w))
        np.testing.assert_array_equal(b, 0)
        np.testing.assert_array_equal(diagnostics[:, 0], 1)
        a = np.full((3, 1, 5, 3, len(m.source.KEYS)), 0.9)
        a[0, ..., m.EARLY] = 0.8
        a[1, ..., m.EARLY] = 0.79
        early = m.early(a)
        np.testing.assert_array_equal(early[:2], False)
        np.testing.assert_array_equal(early[2], True)


if __name__ == "__main__":
    unittest.main()
