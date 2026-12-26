"""Checks for R1780 and R1781."""

import unittest

import numpy as np
import rtm_trust_cause_scale_score as study
import torch


class ScaleChecks(unittest.TestCase):
    def test_isolation(self):
        x = torch.arange(48, dtype=torch.float64).reshape(1, 2, 24)
        b = study.trial.norm.normalize(x)
        for i in range(2):
            for j in range(2):
                z = study.trial.select(x, b, i, j)
                self.assertTrue(torch.equal(z[..., :8], x[..., :8]))
                self.assertTrue(torch.equal(z[..., 8:16], (b if i else x)[..., 8:16]))
                self.assertTrue(torch.equal(z[..., 16:], (b if j else x)[..., 16:]))

    def test_mixed_effects(self):
        r, p, c = np.indices((2, 2, 2))
        out = study.decompose(5 + 3 * r + 5 * p - 2 * c + 4 * p * c - 6 * r * p * c)
        self.assertEqual(
            out["contributions"], {"refit": 1, "previous": 5, "current": -2}
        )
        self.assertEqual(len(out["perOrder"]), 6)
        self.assertTrue(out["predictedSignAndOrder"])

    def test_tie_or_negative_fails(self):
        r, p, c = np.indices((2, 2, 2))
        for a in (r + p, -3 * r - c, np.ones_like(r)):
            self.assertFalse(study.decompose(a)["predictedSignAndOrder"])

    def test_reverse(self):
        x = np.random.default_rng(1781).random((2, 2, 2))
        f = study.decompose(x)
        g = study.decompose(1 - x)
        for k in study.FACTORS:
            self.assertAlmostEqual(f["contributions"][k], -g["contributions"][k])

    def test_missing_cell(self):
        x = np.zeros((2, 2, 2))
        x[0, 1, 1] = np.nan
        with self.assertRaises(AssertionError):
            study.decompose(x)
