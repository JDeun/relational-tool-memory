"""Synthetic probability and decision checks for the paired error audit."""

import unittest
from math import comb

import numpy as np
from rtm_repair_twinrisk_check import calibrate, states

_ROWS = [(k, l) for k in range(17) for l in range(17 - k)]
_PAIRS = ((1, 1), (-1, -1), (-1, 1), (1, -1))


def _decision(p, mismatch, q, w, v, b, t):
    first = _PAIRS[w][v] * (-1) ** b
    second = _PAIRS[w][1 - v] * (-1) ** t
    support = []
    for h, prior in zip(_PAIRS, (7 * q, q, 1 - q, 1 - q), strict=True):
        error = h[v] != first
        other = h[1 - v] != second
        if error != other:
            chance = mismatch / 2
        elif error:
            chance = p - mismatch / 2
        else:
            chance = 1 - p - mismatch / 2
        support.append(prior * chance)
    keep = np.average(np.array(_PAIRS) > 0, axis=0, weights=support)
    final = tuple(
        initial if prob >= 0.5 - 1e-12 else -initial
        for initial, prob in zip(_PAIRS[w], keep, strict=True)
    )
    return _PAIRS.index(final)


class TwinRiskCheck(unittest.TestCase):
    def setUp(self):
        self.mass, self.estimate = calibrate()
        self.copy = np.linspace(1, 0, 17)
        self.q = np.random.default_rng(7224).uniform(0.01, 0.99, (4, 16))

    def test_calibration_by_conditioning_on_disagreements(self):
        self.assertEqual(self.mass.shape, (6, 153))
        self.assertEqual(self.estimate.shape, (153,))
        expected = []
        for p in (0.1, 0.125, 0.2, 0.275, 0.3, 0.35):
            both = (p - 0.08) / 0.84
            probabilities = []
            for k, n in _ROWS:
                count = comb(16, k) * 0.16**k * 0.84 ** (16 - k)
                given = comb(16 - k, n) * both**n * (1 - both) ** (16 - k - n)
                probabilities.append(count * given)
            expected.append(probabilities)
        np.testing.assert_allclose(self.mass, expected, rtol=1e-14, atol=0)
        np.testing.assert_allclose(self.mass.sum(axis=1), 1, rtol=0, atol=1e-15)
        prior = np.array(expected)[[0, 2, 4]]
        mean = np.array([0.1, 0.2, 0.3]) @ prior / prior.sum(axis=0)
        np.testing.assert_allclose(self.estimate, mean, rtol=0, atol=1e-15)
        self.assertEqual(self.estimate[-1], 0.2)

    def test_four_methods_against_observable_responses(self):
        out = states(self.q, self.estimate, self.copy)
        self.assertEqual(out.shape, (153, 4, 2, 2, 2, 4, 16))
        self.assertEqual(out.dtype, np.int8)
        self.assertTrue(np.isin(out, range(4)).all())
        for row, (k, n) in enumerate(_ROWS):
            # Every calibration table, with varied slots, inspection orders,
            # truths and both response errors.
            settings = [
                (0.2, 0.16),
                (0.2, 0.32 * (1 - self.copy[k])),
                (self.estimate[row], 0.16),
                (0.08 + 0.84 * (n + 0.5) / (17 - k), 0.16),
            ]
            for w, v, b, t in np.ndindex(4, 2, 2, 2):
                slot = (row + 5 * w + 3 * v + 2 * b + t) % 16
                q = self.q[w, slot]
                expected = [_decision(p, m, q, w, v, b, t) for p, m in settings]
                self.assertEqual(out[row, w, v, b, t, :, slot].tolist(), expected)

    def test_impossible_copy_outcomes_and_ties(self):
        self.copy.fill(1)
        self.q.fill(0.5)
        baseline = states(self.q, self.estimate, self.copy)
        self.q[:, ::2] = 0
        self.q[:, 1::2] = 1
        out = states(self.q, self.estimate, self.copy)
        np.testing.assert_array_equal(out[..., 1, :], baseline[..., 1, :])
        # A negative first reply and positive second reply give the first
        # label a keep probability of (3 + 11q)/(21 - 5q).
        p = np.array([0.5, 0.5 - 5e-13, 0.5 - 2e-12])
        self.q[0, :3] = (21 * p - 3) / (11 + 5 * p)
        out = states(self.q, self.estimate, self.copy)
        np.testing.assert_array_equal(
            out[:, 0, 0, 1, 0, 0, :3], np.tile([0, 0, 2], (153, 1))
        )

    def test_invalid_inputs(self):
        for q, estimate, copy in (
            (self.q.T, self.estimate, self.copy),
            (self.q, np.full(153, 0.07), self.copy),
            (self.q, self.estimate[:-1], self.copy),
            (self.q, self.estimate, np.full(17, np.nan)),
            (self.q, self.estimate, self.copy + 0.1),
        ):
            with self.assertRaises(ValueError):
                states(q, estimate, copy)
