"""Synthetic noisy-label calibration checks. No model predictions or archives."""

import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_probe_fit as m


class ProbeFit(unittest.TestCase):
    def test_exact_seed_and_joint_bit_marginal(self):
        q = np.array([0.125, 0.625])
        for env, paths in enumerate((3, 5)):
            joint = np.zeros((4913, paths, 2))
            joint[0, 0] = [0.25, 0]
            joint[1, 1] = [0.125, 0.125]
            joint[1, 2] = [0.0, 0.125]
            joint[-1, -1] = [0, 0.375]
            expected = np.zeros((4913, 2))
            expected[0] = [0.21875, 0.03125]
            expected[1] = [0.203125, 0.171875]
            expected[-1] = [0.140625, 0.234375]
            for size in (128, 2048, 32768):
                draw = m.sample(joint, q, env, size, 63)
                rng = np.random.default_rng([5637, env, size, 63])
                np.testing.assert_array_equal(
                    draw.ravel(), rng.multinomial(size, expected.ravel())
                )
                self.assertEqual(draw.shape, (4913, 2))
                self.assertEqual(draw.dtype, np.int64)
                self.assertEqual(draw.sum(), size)

    def test_correct_confirmation_rates_recover_clean_population_moments(self):
        # Integer frequencies make the noisy bit distribution exact.
        clean = np.array([[4, 12], [20, 4], [4, 4]])
        q = np.array([0.25, 0.75])
        bits = (clean @ np.stack((1 - q, q), axis=1)).astype(int)
        p = np.array([0.875, 0.125, 0.75])
        result = m.estimate(bits, p, q)
        dx = p[:, None] - 0.5
        a = (clean * dx**2).sum() / clean.sum()
        b = (clean * dx * (np.arange(2) - 0.5)).sum() / clean.sum()
        self.assertTrue(0 < b / a < 1)
        np.testing.assert_allclose(result, [a, b, b / a], rtol=0, atol=1e-14)
        corrected = 0.5 + result[2] * dx
        risk = (clean * (corrected - np.arange(2)) ** 2).sum() / clean.sum()
        self.assertAlmostEqual(risk, 0.25 - b**2 / a)

    def test_leading_draw_and_head_axes_weight_every_observation(self):
        rng = np.random.default_rng(5)
        draws = rng.integers(0, 15, size=(2, 3, 5, 2))
        p = rng.random((3, 4, 5))
        q = np.array([0.12, 0.33])
        result = m.estimate(draws, p, q)
        self.assertEqual(result.shape, (2, 3, 3, 4, 3))
        for i, j, a, b in np.ndindex(result.shape[:-1]):
            x, z = np.repeat(
                np.indices((5, 2)).reshape(2, -1), draws[i, j].ravel(), axis=1
            )
            delta = p[a, b, x] - 0.5
            second = np.mean(delta**2)
            cross = np.mean(delta * (z - q.mean()) / (q[1] - q[0]))
            expected = [second, cross, np.clip(cross / second, 0, 1)]
            np.testing.assert_allclose(result[i, j, a, b], expected, rtol=0, atol=1e-14)

    def test_degenerate_cases_and_clipping(self):
        # Row 1 is unobserved. Its nonzero prediction contributes nothing.
        draws = np.array([[0, 10], [0, 0]])
        p = np.array([[0.75, 0.3], [0.25, 0.9], [0.5, 0.0]])
        fitted = [0.25, 0.75]
        values = m.estimate(draws, p, fitted)
        np.testing.assert_array_equal(values[:, 0], [0.0625, 0.0625, 0])
        np.testing.assert_array_equal(values[:, 1], [0.25, -0.25, 0])
        np.testing.assert_array_equal(values[:, 2], [1, 0, 0])
        flat = m.estimate(draws, p, [0.25, 0.25])
        np.testing.assert_array_equal(flat[:, 1:], 0)
        negative = m.estimate(draws, p, fitted[::-1])
        np.testing.assert_array_equal(negative[:, 1], -values[:, 1])
        np.testing.assert_array_equal(negative[:, 2], 0)

    def test_reject_invalid_samples_or_indices(self):
        joint = np.zeros((4913, 3, 2))
        joint[0, 0, 0] = 1
        for params in ((0, 123, 0), (2, 128, 0), (1, 128, -1), (0, 128, 64)):
            with self.assertRaises(ValueError):
                m.sample(joint, [0.2, 0.5], *params)
        for draws, p, q in (
            ([[0, 0]], [0.5], [0.1, 0.2]),
            ([[-1, 2]], [0.4], [0.1, 0.2]),
            ([[1, 2]], [0.2, 0.4], [0.1, 0.2]),
            ([[1, 2]], [np.nan], [0.1, 0.2]),
            ([[1, 2]], [0.4], [-0.1, 0.2]),
            ([[1, 2]], [0.4], [0.1]),
        ):
            with self.assertRaises(ValueError):
                m.estimate(draws, p, q)
