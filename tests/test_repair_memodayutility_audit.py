"""Synthetic checks for sign, bin edges, empty bins and confidence ties."""

import unittest

import numpy as np
from rtm_repair_memodayutility_audit import fit, select


def sample():
    rng = np.random.default_rng(814)
    scores = rng.integers(-1, 2, (2, 2, 7, 3, 9, 16, 16)).astype(np.float32)
    prob = rng.choice([0.0, 0.249, 0.25, 0.499, 0.5, 0.749, 0.75, 1.0], (2, 2, 16, 16))
    labels = rng.integers(2, size=(2, 16, 16, 2))
    return scores, prob, labels


class UtilityAudit(unittest.TestCase):
    def test_each_decision(self):
        scores, prob, labels = sample()
        result = fit(scores, prob, labels)
        expected = np.zeros((2, 7, 3, 4, 5, 2), np.int64)
        for panel, model, ctx, item in np.ndindex(prob.shape):
            b = np.searchsorted(
                [0.25, 0.5, 0.75], prob[panel, model, ctx, item], side="right"
            )
            left, right = labels[panel, ctx, item]
            decisions = scores[panel, model, :, :, :, ctx, item] > 0
            for m in range(5):
                plus, minus = decisions[..., 4 + m], decisions[..., 4 - m]
                target = expected[model, :, :, b, m]
                target[..., 0] += plus == left
                target[..., 0] += minus == right
                target[..., 1] += plus == right
                target[..., 1] += minus == left
        self.assertEqual(result.dtype, np.int64)
        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(result[..., 0, 0], result[..., 0, 1])

    def test_zero_and_asymmetric_ticks(self):
        scores, prob, labels = sample()
        labels[...] = [1, 0]
        scores.fill(0)
        scores[:, :, :, :, 7] = 1.0
        prob.fill(1)
        out = fit(scores, prob, labels)
        np.testing.assert_array_equal(out[:, :, :, :3], 0)
        np.testing.assert_array_equal(out[:, :, :, 3, 3, 0], 1024)
        np.testing.assert_array_equal(out[:, :, :, 3, 3, 1], 0)
        np.testing.assert_array_equal(out[:, :, :, 3, 0], 512)

    def test_multidimensional_confidence(self):
        counts = fit(*sample())
        prob = np.array([[1, 0.81, 0.5], [0.695, 0.75, 0.99]])
        actual = select(counts, prob)
        self.assertEqual(actual.dtype, np.uint8)
        expected = np.empty((2, 7, 3, 4, 2, 3), np.uint8)
        for addr in np.ndindex(expected.shape):
            p = prob[addr[-2:]]
            scores = [p * a + (1 - p) * b for a, b in counts[addr[:-2]]]
            best = max(scores)
            expected[addr] = (
                0
                if p == 0.5
                else min(j for j, v in enumerate(scores) if best - v <= 1e-10)
            )
        np.testing.assert_array_equal(expected, actual)
        np.testing.assert_array_equal(select(counts, np.float64(1)), actual[..., 0, 0])

    def test_near_tie_and_no_evidence(self):
        counts = np.zeros((2, 7, 3, 4, 5, 2), np.int64)
        counts[0, ..., 1, :] = [3, 3]
        counts[0, ..., 3, :] = [4, 0]
        probs = np.array([0.5, 0.61, 0.75, 0.75 + 1e-11, 0.75 + 1e-10, 1])
        out = select(counts, probs)
        np.testing.assert_array_equal(out[1], 0)
        np.testing.assert_array_equal(
            out[0], np.broadcast_to([0, 1, 1, 1, 3, 3], out[0].shape)
        )

    def test_invalid_inputs(self):
        s, p, y = sample()
        counts = fit(s, p, y)
        for args in (
            (s[0], p, y),
            (s, p.astype(np.float32), y),
            (s, p, y + 2),
            (s, p + 1, y),
        ):
            with self.assertRaises(ValueError):
                fit(*args)
        s.flat[0] = np.nan
        with self.assertRaises(ValueError):
            fit(s, p, y)
        for q in ([0.499], [1.1], [np.nan], np.ones(1, np.float32)):
            with self.assertRaises(ValueError):
                select(counts, np.asarray(q))
        with self.assertRaises(ValueError):
            select(-counts, np.array([1.0]))
