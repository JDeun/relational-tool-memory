"""Question/source quartet diagnostics on artificial training contexts."""

import unittest

import numpy as np
from rtm_repair_memodaydory_budget import predict as budget
from rtm_repair_memodaydory_cross import predict as earlier
from rtm_repair_memodaydory_refit import predict, summarize
from rtm_repair_memodaydory_refitcheck import cancellation, verify
from test_repair_memodaydory_cross import synthetic


class TestRefit(unittest.TestCase):
    def setUp(self):
        self.layout = np.random.default_rng(1447).permutation(32).reshape(8, 4)
        c, q = self.layout // 4, self.layout // 2 % 2
        first = c % 2 == 0
        self.y = np.stack((first, first ^ (q == c // 2 % 2)), axis=-1).ravel()

    def test_interaction_terms_and_bound(self):
        exact = np.where(self.y, 1.0, -1.0)
        scores = np.tile(exact, (3, 5, 1))
        scores[:, 1] = -exact
        scores[:, 4] = -exact
        report = summarize(scores, self.y, self.layout)
        self.assertEqual(report["hits"], [[64, 0, 64]] * 3)
        self.assertEqual(report["conflictBoth"], [[16, 0, 16]] * 3)
        self.assertEqual(report["invariantBoth"], [[16, 0, 16]] * 3)
        self.assertEqual(report["signedTerms"], [[4.0, 0.0, -4.0]] * 3)
        self.assertEqual(report["signedConflict"], [[2.0, -2.0, 2.0]] * 3)
        self.assertEqual(report["absoluteInvariant"], [[0.0, 0.0, 0.0]] * 3)
        self.assertEqual(report["oracle"], [[64] * 4] * 3)
        scores[:, 3] = -exact
        report = summarize(scores, self.y, self.layout)
        self.assertEqual(report["signedTerms"], [[0.0, 4.0, -4.0]] * 3)
        y = self.y.copy()
        y[0] ^= True
        with self.assertRaises(AssertionError):
            summarize(scores, y, self.layout)

    def test_matched_and_perturbed_reports(self):
        raw, _, _ = synthetic()
        raw["norm"][:] = np.linspace(3, 17, 64)
        d = raw["pre"].shape[1]
        ids = self.layout.ravel()
        group = np.repeat(ids // 4, 2)
        for key in ("x", "z"):
            # Use identical report features for both questions of a language.
            f = raw[key][:, d:-1].copy().reshape(32, 2, d)
            raw[key][:, d:-1] = f[2 * (ids // 4) + ids % 2].reshape(64, d)
        for n in range(2):
            if n:
                raw["x"][0, d] += 0.01
            prior = budget(raw, self.y, group, earlier(raw, self.y, group))
            scores = predict(raw, group, prior)
            self.assertTrue(verify(raw, group, prior, scores)["reproduced"])
            test = cancellation(raw, self.layout, prior, scores)
            self.assertLess(
                max(np.subtract(test["maxDirectContrast"], test["maxDirectBound"])),
                1e-8,
            )
            self.assertAlmostEqual(test["maxRelationDifference"][0], n * 0.01, places=6)
            if not n:
                self.assertLess(max(test["maxDirectContrast"]), 1e-9)
            bad = scores.copy()
            bad[2, 1, 0] += 1
            with self.assertRaises((AssertionError, ArithmeticError, ValueError)):
                verify(raw, group, prior, bad)
