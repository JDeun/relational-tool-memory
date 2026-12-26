"""Synthetic checks for the context experiment's paired analysis."""

import itertools
import math
import statistics
import unittest

import numpy as np
import rtm_context_metrics as m


class ContextMetrics(unittest.TestCase):
    def setUp(self):
        self.prob = np.full((18, 48), 0.5)
        self.truth = np.tile([1, 1, 0, 0], 12)
        self.cost = np.zeros_like(self.prob)

    def test_paired_reference(self):
        rng = np.random.default_rng(583811)
        prob = rng.integers(33, size=(18, 48)) / 32
        cost = rng.integers(65, size=(18, 48)) / 64
        result = m.metrics(prob, self.truth, cost)
        for value in result.values():
            self.assertIsInstance(value, np.ndarray)
            self.assertEqual(value.shape, (18,))
        for i in range(18):
            brier = (
                sum((p - y) ** 2 for p, y in zip(prob[i], self.truth, strict=True)) / 48
            )
            self.assertAlmostEqual(result["pre"][i], brier)
            self.assertAlmostEqual(result["post"][i], sum(cost[i]) / 48)
            order = sum(a + b > c + d for a, b, c, d in prob[i].reshape(12, 4))
            agree = sum((a > 0.5) == (b > 0.5) for a, b in prob[i].reshape(24, 2)) / 24
            self.assertEqual(result["order"][i], order)
            self.assertEqual(result["agree"][i], agree)
            diff = [sum(row) / 4 for row in (cost[i] - cost[0]).reshape(12, 4)]
            avg = sum(diff) / 12
            se = statistics.stdev(diff) / math.sqrt(12)
            self.assertAlmostEqual(result["delta"][i], avg)
            self.assertAlmostEqual(result["se"][i], se)
            self.assertEqual(result["passes"][i], avg >= 0.005 and avg > 2 * se)
            self.assertEqual(result["semantic"][i], 0.25 - brier >= 0.01 and order >= 9)
            # Direct enumeration uses all signed means, including the observed one.
            count = sum(
                sum(d * s for d, s in zip(diff, signs, strict=True)) / 12 >= avg
                for signs in itertools.product((-1, 1), repeat=12)
            )
            self.assertEqual(result["sign"][i], count / 4096)

    def test_ties_and_thresholds(self):
        self.cost[1] = 0.005
        self.cost[2] = 0.00499
        self.cost[3, :4] = 0.12
        self.prob[1, :36] = self.truth[:36]
        self.prob[2, :32] = self.truth[:32]
        self.prob[3] = np.tile([0.5, 0.7, 0.45, 0.5], 12)
        self.prob[4] = np.tile([0.501, 0.5, 0.5, 0.499], 12)
        r = m.metrics(self.prob, self.truth, self.cost)
        np.testing.assert_array_equal(r["order"][:5], [0, 9, 8, 12, 12])
        np.testing.assert_array_equal(r["agree"][:5], [1, 1, 1, 0.5, 0.5])
        np.testing.assert_array_equal(
            r["semantic"][:5], [False, True, False, True, False]
        )
        np.testing.assert_array_equal(r["sign"][:4], [1, 1 / 4096, 1 / 4096, 0.5])
        np.testing.assert_array_equal(r["passes"][:4], [False, True, False, False])

    def test_sign_ties_and_block_cancellation(self):
        self.cost[:] = 0.5
        self.cost[1, :4] += 0.125
        self.cost[1, 4:8] -= 0.125
        self.cost[2, :] += np.tile([0.25, -0.25, 0.25, -0.25], 12)
        self.cost[3, :] -= 0.125
        r = m.metrics(self.prob, self.truth, self.cost)
        np.testing.assert_array_equal(r["sign"][:4], [1, 0.75, 1, 1])
        self.assertEqual(r["se"][2], 0)
        self.assertFalse(r["passes"].any())

    def test_reject_misaligned_or_invalid_inputs(self):
        p, y, c = self.prob, self.truth, self.cost
        for args in (
            (p[:, :47], y, c),
            (p, y[:-1], c),
            (p, y, c[1:]),
            (p, y * 2, c),
            (p + 1, y, c),
            (p * np.nan, y, c),
            (p, y, c - 1),
            (p, y, c + np.inf),
        ):
            with self.assertRaises(ValueError):
                m.metrics(*args)
