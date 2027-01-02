"""Guard the acceptance gates and the distinction between observations and action."""

import unittest

import numpy as np
import rtm_repair_substitute_phase as phase
import rtm_repair_substitute_score as sub
import rtm_repair_tied_factor as factor
import rtm_repair_tied_score as tied
import rtm_repair_tied_uncertainty as unc


class ComparisonTest(unittest.TestCase):
    def test_global_vs_local(self):
        r = np.full((2, 2, 6, 35, 5, 2), 0.55)
        r[:, :, 0, 0] = 0.699
        r[:, :, 5, 0] = 0.7
        r[0, 1, 3, 30, 4, 0] = 0.701
        r[1, 0, 2, 34, 2, 0] = 0.692
        s = tied.tests(r, np.full((2, 2), 7 / 15))
        self.assertTrue(s["compact"].all() and s["improve"].all())
        self.assertTrue(s["localPass"][:, :, 5].all())
        self.assertFalse(s["adopt"])
        self.assertEqual(s["gate"].size - s["gate"].sum(), 2)
        np.testing.assert_array_equal(s["winner"][0, 1, 4, 0, 0], [3, 30])
        np.testing.assert_array_equal(s["winner"][1, 0, 2, 0, 1], [2, 34])
        r[0, 1, 5, 0, 3, 0] = 0.697
        s = tied.tests(r, np.full((2, 2), 7 / 15))
        self.assertFalse(s["compact"].all() or s["improve"].all())

    def test_stratification(self):
        r = np.random.default_rng(210).random((2, 2, 6, 35, 5, 2, 16))
        center, _, _ = unc.bootstrap(r)
        self.assertEqual(center.shape, (2, 10, 5))
        means = r.mean((-1, -2))
        target = (means[:, :, 5, 0] - means[:, :, :, 2:31].max((2, 3))).mean(1)
        np.testing.assert_allclose(center[:, 8], target, atol=1e-12)
        effects = factor.factor(means[:, :, :, 0])
        np.testing.assert_allclose(effects[:, :, 9].mean(1), center[:, 0], atol=1e-12)

    def test_different_gates(self):
        r = np.full((2, 9, 4, 2), 0.55)
        r[:, 0] = 0.555
        r[0, 6, 3, 1] = 0.5541
        y = sub.tests(r)
        self.assertTrue(y["limited"].all())
        self.assertFalse(y["strong"].all())
        r[0, 0, 0, 0] = 0.5489
        self.assertFalse(sub.tests(r)["limited"].all())

    def test_sustained_sign(self):
        w = np.full((1, 1, 2, 48, 720, 2), -1.0)
        w[..., 0:7, :] = 1.0
        w[..., 10:18, :] = 1.0
        w[..., 480:, 0] = 1.0
        lag, _ = phase.recovery(w, np.ones((1, 720), bool))
        np.testing.assert_array_equal(lag[..., 0], 10)
        np.testing.assert_array_equal(lag[..., 1], 240)
        np.testing.assert_array_equal(lag[:, :, :, ::2, 2], 0)
        np.testing.assert_array_equal(lag[:, :, :, 1::2, 2], 240)
