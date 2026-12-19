"""Check R1796 against exhaustive donor selection and a scalar grid."""

import unittest

import numpy as np
import rtm_trust_receipt_constant as testable


class ConstantChecks(unittest.TestCase):
    def test_exact_expectation(self):
        rng = np.random.default_rng(1796)
        a, m, w = rng.random((3, 2, 4, 3))
        y = rng.integers(2, size=(4, 3))
        for e in (0.01, 0.1, 0.25):
            result = testable.analyze(a, m, y, w, e)
            total = 0.0
            for i in range(4):
                for j in range(4):
                    if i == j:
                        continue
                    for t, mass in enumerate((1 - e, e)):
                        for weight in w[t, j]:
                            p = a[:, i] + weight * (m[:, i] - a[:, i])
                            total += (
                                mass * testable.score.loss(p, y[i], e) / (4 * 3 * 3)
                            )
            self.assertAlmostEqual(total, result["other"])
            best = min(
                testable.score.loss(a + b * (m - a), y, e).mean()
                for b in np.linspace(0, 1, 501)
            )
            self.assertTrue(-1e-12 <= best - result["constant"] <= 1.01e-6)

    def test_constant_weight_and_zero_gap(self):
        a = np.ones((2, 3, 2))
        y = np.zeros((3, 2))
        for m in (a, a * 0):
            result = testable.analyze(a, m, y, a * 0.37, 0.1)
            self.assertAlmostEqual(result["vsOther"], 0.0)
            self.assertAlmostEqual(result["constant"], m.mean())
            self.assertAlmostEqual(result["bestWeight"], 1.0 - m.mean())
