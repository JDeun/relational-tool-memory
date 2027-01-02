"""Synthetic tests of the four crossing interventions and six confidence intervals."""

import unittest

import numpy as np
from rtm_repair_memodaycausefact_audit import contexts, intervals
from rtm_repair_memodaytwinnative_score import contrasts


def example():
    rng = np.random.default_rng(963601)
    scores = rng.integers(-1, 2, size=(2, 2, 24, 3, 3, 16, 16)).astype(np.float32)
    routes = rng.integers(3, size=(3, 3, 2, 2, 2, 32), dtype=np.uint8)
    ticks, cause, prior = np.tile(routes, (1, 1, 1, 1, 2, 1))
    truth = rng.choice([-1, 1], size=(3, 2, 32))
    labels = rng.random((16, 16, 2)) > 0.5
    return scores, ticks, cause, prior, truth, labels


class FactorialAudit(unittest.TestCase):
    def test_crossed_decisions(self):
        scores, ticks, cause, prior, truth, labels = example()
        expected = np.zeros((2, 2, 2, 3, 4, 3, 16))
        for h, r, twin, site in np.ndindex(3, 2, 2, 32):
            idx = h, r, twin, 1, site
            ctx = site % 16
            answers = labels[ctx, :, 0 if truth[h, twin, site] > 0 else 1]
            for k in range(4):
                bank = cause[idx] if k < 2 else 2
                level = ticks[idx] if k % 2 == 0 else prior[idx]
                for reader, arm in enumerate((0, 3, 4)):
                    pred = scores[:, :, arm, bank, level, ctx, :] > 0
                    expected[:, :, r, reader, k, h, ctx] += (pred == answers).sum(
                        -1
                    ) / 2
        actual = contexts(scores, ticks, cause, prior, truth, labels)
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(actual.dtype, np.float64)

    def test_paired_intervals(self):
        inputs = contexts(*example())
        a, b, c, d = np.moveaxis(inputs, 4, 0)
        # Build independent reference contrasts around a common zero baseline.
        controls = np.stack(
            (np.zeros_like(a), d - a, b - a, c - a, d - c, d - b, (b - a) - (d - c)),
            axis=4,
        )
        _, ref = contrasts(controls)
        result = intervals(inputs)
        np.testing.assert_allclose(result, ref[..., 1:, :], atol=1e-12, rtol=0)
        self.assertEqual(result.dtype, np.float64)

    def test_no_interaction(self):
        grid = np.zeros((2, 2, 2, 3, 4, 1, 16))
        grid[..., 0, :, :] = 6
        grid[..., 1, :, :] = 4
        grid[..., 2, :, :] = 3
        grid[..., 3, :, :] = 1
        expected = np.array([80, 32, 48, 32, 48, 0])
        np.testing.assert_array_equal(
            intervals(grid), np.broadcast_to(expected[:, None], (2, 2, 2, 3, 6, 2))
        )

    def test_invalid(self):
        args = example()
        args[2][0, 0, 0, 3, 2] = (args[2][0, 0, 0, 1, 2] + 1) % 3
        with self.assertRaises(AssertionError):
            contexts(*args)
        args[1].flat[0] = 3
        with self.assertRaises(ValueError):
            contexts(*args)
        with self.assertRaises(ValueError):
            intervals(np.zeros((2, 2, 2, 3, 4, 0, 16)))
