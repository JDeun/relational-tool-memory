import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_resolution as trial


class ResolutionTest(unittest.TestCase):
    def test_merge(self):
        rows = trial.split.grid()
        idx = trial.merged(rows)
        np.testing.assert_array_equal(np.unique(idx), np.arange(33 * 9 * 9))
        self.assertEqual(idx[81], idx[17 * 81])
        a = np.ones((len(rows), 2))
        reduced = trial.reduce(a, idx)
        np.testing.assert_array_equal(reduced.sum(0), a.sum(0))

    def test_synthetic_rates(self):
        rows = trial.split.grid()
        g = np.indices((17, 17, 17)).reshape(3, -1).T
        law = trial.joints(rows, np.array([0.08, 0.46]), g)
        p = trial.predictions(law, rows)
        self.assertGreater(np.max(abs(p[1] - 0.5)), 0.05)
        np.testing.assert_allclose(p[1], p[2], rtol=0, atol=1e-12)
        np.testing.assert_allclose(p[0], 0.5, rtol=0, atol=1e-12)

    def test_separate_laws_and_threshold(self):
        scores = np.full((4, 3, 3, 3), 0.25)
        scores[:, :, 1:, :2] = 0.2498
        scores[1, 1, 2, 1] = 0.24999
        scores[3, 0, 1, 0] = 0.26
        _, gate, strict = trial.qualify(scores)
        self.assertTrue(gate[:, 2].all())
        self.assertFalse(gate[1, 1, 1])
        self.assertTrue(strict[1, 1, 1])
        self.assertFalse(strict[3, 0, 0])
        with self.assertRaises(ValueError):
            trial.qualify(scores[1:])
