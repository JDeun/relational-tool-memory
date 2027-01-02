"""Synthetic checks for the R5639 moment and R5672 archive diagnostics."""

import json
import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_archive_policy as planner
import rtm_carry_online_budget_confirmation_source_coherence as m


def distributions(low, high):
    """Independent Bernoulli convolution at each fixed number of high positions."""
    rows = []
    for h in range(17):
        row = np.ones(1)
        for p in [low] * (16 - h) + [high] * h:
            row = np.convolve(row, [1 - p, p])
        rows.append(row)
    return np.stack(rows)


class Coherence(unittest.TestCase):
    def test_all_fixed_class_compositions(self):
        for rates in ((0.125, 0.625), (0.13, 0.27), (0, 1)):
            laws = distributions(*rates)
            result = m.estimate(laws, np.arange(17), rates)
            self.assertEqual(result.shape, (17, 3))
            signed_sum = 2 * np.arange(17) - 16
            pair = (rates[1] - rates[0]) ** 2 * (signed_sum**2 - 16) / 4
            np.testing.assert_allclose(result[:, 0], pair, rtol=0, atol=2e-14)
            for col in (1, 2):
                np.testing.assert_allclose(
                    result[:, col], (signed_sum / 16) ** 2, rtol=0, atol=2e-14
                )

    def test_homogeneous_and_mixed_environments(self):
        rates = [0.21, 0.39]
        laws = distributions(*rates)
        homogeneous = (laws[0] + laws[16]) / 2
        mixture = 2 / 3 * homogeneous + 1 / 3 * laws[8]
        # Pool the histories before clipping. Both environments have the
        # same expected number of mismatches but different pair moments.
        self.assertAlmostEqual((homogeneous - mixture) @ np.arange(17), 0)
        result = m.estimate([homogeneous, mixture], np.arange(17), rates)
        np.testing.assert_allclose(result[:, 1], [1, 2 / 3], rtol=0, atol=1e-14)
        np.testing.assert_allclose(result[:, 2], [1, 2 / 3], rtol=0, atol=1e-14)

    def test_weighted_histories_match_expanded_ordered_pairs(self):
        t = np.array([2, 8, 2, 0, 14], dtype=np.uint8)
        counts = np.random.default_rng(17).integers(0, 8, (3, 2, len(t)))
        result = m.estimate(counts, t, [0.2, 0.6])
        self.assertEqual(result.shape, (3, 2, 3))
        for i, j in np.ndindex(counts.shape[:-1]):
            observed = np.repeat(t, counts[i, j])
            bits = (np.arange(16) < observed[:, None]) - 0.4
            products = bits[:, :, None] * bits[:, None, :]
            moment = products[:, ~np.eye(16, dtype=bool)].sum(1).mean()
            self.assertAlmostEqual(result[i, j, 0], moment)
            np.testing.assert_allclose(
                m.estimate(10 * counts[i, j], t, [0.2, 0.6]), result[i, j]
            )

    def test_clip_and_nonpositive_gap(self):
        t = [0, 8, 16]
        result = m.estimate(np.eye(3), t, [0.25, 0.75])
        np.testing.assert_array_equal(result[:, 0], [60, -4, 60])
        np.testing.assert_array_equal(result[:, 1], [3.8125, -0.1875, 3.8125])
        np.testing.assert_array_equal(result[:, 2], [1, 0, 1])
        for rates in ([0.5, 0.5], [0.75, 0.25]):
            got = m.estimate(np.eye(3), t, rates)
            np.testing.assert_array_equal(got[:, 0], result[:, 0])
            np.testing.assert_array_equal(got[:, 1:], 0)

    def test_reject_invalid_rows_weights_and_rates(self):
        for counts in ([0, 0], [1, -1], [0, np.nan], [1, np.inf], [[1, 1], [0, 0]], 1):
            with self.assertRaises(ValueError):
                m.estimate(counts, [0, 1], [0.2, 0.3])
        for t in ([0], [0, 17], [1.5, 3], [2, -1], [0, np.nan], [[0, 1]]):
            with self.assertRaises(ValueError):
                m.estimate([1, 2], t, [0.2, 0.3])
        for rates in ([0.2], [0.2, 1.1], [0.2, np.nan], [-0.1, 0.5]):
            with self.assertRaises(ValueError):
                m.estimate([1, 2], [0, 1], rates)


class PosteriorDiagnostic(unittest.TestCase):
    def setUp(self):
        self.states = np.array(
            [
                (k, a, x, c, z)
                for k in range(3)
                for a in range(k + 1)
                for x in range(a + 1)
                for c in range(3 - k)
                for z in range(c + 1)
            ][::-1]
        )
        self.child = planner.graph(self.states)
        self.mass = np.arange(1, len(self.states) + 1, dtype=float)
        self.mass /= self.mass.sum()
        k, a, x, c, z = self.states.T
        # Independent uniform priors give closed-form beta posterior means.
        rate = (k + 1) / 4
        t, v = (x + 1) / (a + 2), (z + 1) / (c + 2)
        self.p = np.column_stack(
            ((1 - rate) * (1 - v), rate * (1 - t), rate * t, (1 - rate) * v)
        )
        self.ref = np.tile([0.125, 0.125, 0.375, 0.375], (len(k), 1))

    def test_coherent_forecasts_can_disagree_under_external_weights(self):
        args = (self.states, self.child, self.p, self.ref, self.mass)
        copies = [a.copy() for a in args]
        d = m.diagnostic(*args)
        json.dumps(d, allow_nan=False)
        self.assertLess(d["mRange"], 1e-15)
        for field in ("Max", "RMS"):
            self.assertLess(max(d["residual" + field]), 1e-15)
            self.assertGreater(min(d["reference" + field]), 0.001)
        for x, y in zip(args, copies, strict=True):
            np.testing.assert_array_equal(x, y)

    def test_constant_forecast_can_be_biased_and_consistent(self):
        self.assertGreater(np.max(abs(self.ref - self.p)), 0.1)
        d = m.diagnostic(self.states, self.child, self.ref, self.p, self.mass)
        self.assertEqual(d.pop("mRange"), 0)
        for field in d.values():
            self.assertEqual(field, [0, 0])

    def test_incoherent_forecast_and_conditional_weighting(self):
        p = self.p.copy()
        p[0, :2] += [0.04, -0.04]
        d = m.diagnostic(self.states, self.child, p, self.ref, self.mass)
        self.assertAlmostEqual(d["mRange"], 0.04)
        self.assertGreater(d["residualMax"][0], 0)
        for branch, (j, k) in enumerate(((1, 2), (0, 3))):
            for label, q in (("residual", p), ("reference", self.ref)):
                total = square = largest = 0.0
                for i, (left, right) in enumerate(self.child[:, branch]):
                    if left < 0:
                        continue
                    predicted = (q[i, j] * p[left] + q[i, k] * p[right]) / (
                        q[i, j] + q[i, k]
                    )
                    for error in p[i] - predicted:
                        total += self.mass[i]
                        square += self.mass[i] * error**2
                        largest = max(largest, abs(error))
                self.assertAlmostEqual(d[label + "Max"][branch], largest)
                self.assertAlmostEqual(
                    d[label + "RMS"][branch], np.sqrt(square / total)
                )

    def test_invalid_graph_probabilities_and_unavailable_mass(self):
        terminal = (self.child < 0).all((1, 2)).astype(float)
        args = [self.states, self.child, self.p, self.ref, self.mass]
        for i, bad in (
            (0, self.states[::-1]),
            (1, self.child[:, :, ::-1]),
            (2, self.p * np.nan),
            (3, np.tile([0, 0.5, 0.25, 0.25], (len(self.states), 1))),
            (4, terminal / terminal.sum()),
            (4, self.mass * 0.5),
        ):
            with self.assertRaises(ValueError):
                m.diagnostic(*args[:i], bad, *args[i + 1 :])
