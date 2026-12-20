import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_cause_score as s


class CauseScores(unittest.TestCase):
    def test_association(self):
        x = np.array([[0.48, 0.02, 0.02, 0.48]])
        np.testing.assert_allclose(s.factorized(x), 0.25)
        direct = np.array([[1.0, 0.0], [0.0, 1.0]])
        floor = s.oracle(direct, x, 0.16)
        self.assertAlmostEqual(floor[0, 0], 0.04 * 0.96)
        self.assertAlmostEqual(floor[0, 1], 0.04 * 0.96)

    def test_correlated_choice(self):
        x = np.array([[0.47, 0.03, 0.48, 0.02]])
        direct = np.array([[0.0, 1.0]])
        base = s.oracle(direct, x, 0.03)
        self.assertAlmostEqual(base[0, 3], 1.0)
        self.assertAlmostEqual(base[0, 1], 0.015 + 0.5 * (0.94 * 0.06 + 0.96 * 0.04))
        self.assertAlmostEqual(base[0, 0], 0.49 * 0.51)

    def test_per_seed_gates(self):
        scores = np.zeros((3, 2, 12, 8, 7))
        scores[..., 2] = 1
        scores[..., 1:7, :2] = 0.03
        scores[2, :, :, 4, 0] = 0
        scores[2, :, :, 4, 1] = 0.0009
        scores[1, :, :, 6, 0] = 0.00009
        doc, f = s.summarize(scores)
        np.testing.assert_array_equal(f, [[1, 1, 1], [1, 1, 0], [0, 1, 1]])
        self.assertTrue(doc["usesRelation"])
        self.assertFalse(doc["separates"] or doc["unique"])
