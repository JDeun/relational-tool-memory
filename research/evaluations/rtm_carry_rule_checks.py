"""Check rule-specific credit by explicit enumeration and independent aggregation."""

import unittest

import numpy as np
import rtm_carry_rule as study


class RuleChecks(unittest.TestCase):
    def test_mass_ratio(self):
        law = np.array(
            [
                [[0.2, 0.1], [0.05, 0.35], [0.12, 0.18]],
                [[0.0, 0.0], [0.3, 0.7], [0.0, 0.0]],
            ]
        )
        s = np.array([[0.3, -0.1, 0.9], [0.3, -0.1, 0.9]])
        d = study.contrast(law, s)
        changed = law[0].sum(1) * np.exp(s[0])
        self.assertAlmostEqual(
            0.4 * np.exp(d[0]) / (0.6 + 0.4 * np.exp(d[0])), changed[1] / changed.sum()
        )
        self.assertEqual(d[1], 0.0)
        np.testing.assert_allclose(
            study.contrast(law[:, ::-1], s[:, ::-1] + 10.0), d, atol=1e-12, rtol=0
        )

    def test_interval_lifetimes(self):
        rng = np.random.default_rng(162501)
        n = 8
        live = rng.uniform(size=(n, n, 2)) * np.tri(n)[..., None]
        live[0] = 0
        law = rng.uniform(size=(n, 3, 2))
        law[:, 1] = live.sum(1)
        mass = law.sum((1, 2))
        law /= mass[:, None, None]
        live /= mass[:, None, None]
        scores = rng.normal(size=(3, n))
        scores[:, 0] = 0
        actual = study.predict(law, live, scores)
        for r, d in enumerate(scores):
            for t in range(n):
                totals = np.tile(law[t, 0] + law[t, 2], (4, 1))
                for start in range(t + 1):
                    span = d[start : t + 1]
                    logs = [sum(span), d[t], sum(span[:-1]), np.mean(span)]
                    totals += np.exp(logs)[:, None] * live[t, start]
                np.testing.assert_allclose(
                    actual[r, :, t], totals[:, 1] / totals.sum(-1), atol=1e-12, rtol=0
                )

    def test_ended_and_later_spans_ignore_write(self):
        paths = np.zeros((4, 2, 4, 4, 2))
        paths[1, 0, 1, 1, 1] = 0.5
        paths[2, 0, 1, 1, 1] = 0.75
        paths[3, 0, 3, 3, 1] = 0.5
        live = study.active(paths)
        law = np.zeros((4, 3, 2))
        law[:, 1] = live.sum(1)
        law[:, 0, 0] = 1 - law[:, 1, 1]
        result = study.predict(law, live, np.array([[0.0, 4.0, 0.0, 0.0]]))
        self.assertGreater(result[0, 0, 1], 0.95)
        np.testing.assert_array_equal(result[0, 0, 2:], [0.0, 0.5])
