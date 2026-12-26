"""Check causal verification policies, restoration and paired uncertainty."""

import unittest

import numpy as np
import rtm_trust_windows_score as test


class Confirmation(unittest.TestCase):
    def test_as_of(self):
        risk = np.array([0.02, 0.03, 0.55, 0.3, 0.8, 0.9, 0.01, 0.7])
        value = np.array([0.0001, 0.0005, 0.0, 0.0001, 0.0006, 0.02, 0.0, 0.0])
        mismatch = risk > 0.7
        choose = test.choice.choices
        before = choose(mismatch, risk, value)
        self.assertEqual(before["value"], 1)
        self.assertEqual(before["risk_50"], 2)
        self.assertEqual(before["conflict"], 4)
        for x in (risk, value, mismatch):
            x[5:] = 0
        self.assertEqual(choose(mismatch, risk, value), before)
        self.assertEqual(choose(np.zeros(8), risk, value)["conflict"], 7)

    def test_windows(self):
        steps = [2, 10, 19, 21, 23, 37, 50, 62]
        changed = np.arange(8) % 2 == 1
        masks = test.trial.masks(steps, changed)
        self.assertEqual(masks.shape, (4, 8, 64))
        for i, step in enumerate(steps):
            until = steps[i + 1] if i < 7 else 64
            self.assertFalse(masks[:, i, :step].any())
            self.assertTrue(masks[0, i, step:].all())
            self.assertEqual(masks[1, i].sum(), 1)
            self.assertEqual(masks[2, i].sum(), until - step)
            self.assertEqual(masks[3, i].sum(), (64 - step) * changed[i])

    def test_comparison(self):
        rng = np.random.default_rng(1254)
        x = rng.uniform(-0.01, 0.01, (3, 128, 64))
        matrix = list(test.compare_all(x))
        for i in range(3):
            for j in range(3):
                ref = test.choice.old.study.compare(x[i] - x[j], True)
                for key in ("gain", "families", "ci"):
                    np.testing.assert_allclose(
                        matrix[i][j][key], ref[key], rtol=0, atol=1e-12
                    )
                self.assertEqual(matrix[i][j]["pass"], ref["pass"])
