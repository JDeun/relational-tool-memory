"""Check explicit reweighting and invariance within each onset and end pair."""

import unittest

import numpy as np
import rtm_carry_preserve as study
import rtm_carry_state_checks as dense


class PreserveChecks(unittest.TestCase):
    def test_explicit(self):
        *_, row, s = dense.inputs(5, 12)
        none, paths, p = study.review.spans(row)
        parts = study.prepare_spans(none, paths)
        scores = study.review.policy(p, s)[0][:, 0]
        result = study.adjust(parts, scores)
        common = np.random.default_rng(1585).normal(size=scores[:, :, :1].shape)
        np.testing.assert_allclose(
            study.adjust(parts, scores + common), result, rtol=0, atol=1e-12
        )
        zero = study.adjust(parts, np.zeros_like(scores))
        np.testing.assert_allclose(
            zero, np.broadcast_to(parts[0], zero.shape), rtol=0, atol=1e-12
        )
        for m, v in enumerate(scores):
            for t in range(len(p)):
                current = none[t, 1]
                for i in range(t + 1):
                    for j in range(i, t + 1):
                        arr = paths[t, :, i, j]
                        if not arr.sum():
                            continue
                        pairs = arr * np.exp(v[t, :, i : j + 1].sum(-1))[:, None]
                        current += pairs[:, 1].sum() * arr.sum() / pairs.sum()
                self.assertAlmostEqual(current, result[m, 0, t], places=12)

    def test_future_and_conservation(self):
        *_, row, s = dense.inputs(5, 64)
        weights = study.timed.ratios(study.timed.timing.prior.components()[0])
        a, base, _ = study.evaluate(row, s, weights)
        alt = tuple(x.copy() for x in row)
        alt[-1][20:] *= 0.01
        s[:, 20:, 1] += 2
        q, _, _ = study.evaluate(alt, s, weights)
        np.testing.assert_array_equal(a[:, :, :20], q[:, :, :20])
        self.assertGreater(abs(a[:, :, 20:] - q[:, :, 20:]).max(), 1e-7)
        np.testing.assert_allclose(
            a[:, 0], a[:, 1] + a[:, 2] - base, rtol=0, atol=1e-12
        )
        x = np.array([0.1, 0.01, 0.99])
        delta = study.redistribute(x, 1 - x, np.array([0.0, 22.0, -24.0]))
        np.testing.assert_allclose((x + delta) + (1 - x - delta), 1, atol=1e-12, rtol=0)
        self.assertEqual(delta[0], 0.0)
        self.assertGreater(delta[1], 0.0)
        self.assertLess(delta[2], 0.0)
