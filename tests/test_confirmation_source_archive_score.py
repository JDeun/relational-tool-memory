import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_archive_score as a


class ArchiveScoreTest(unittest.TestCase):
    def test_amortized(self):
        states = np.array([[1, 1, 1, 0, 0], [1, 1, 0, 1, 1]])
        cells = np.zeros((2, 4, 7))
        cells[:, 2, 1] = 1
        mass = np.array([[[0.7, 0.3]]])
        score = a.integrate(
            states, mass, cells, np.array([[0.1, 0.2, 0.3, 0.4]]), [1, 4]
        )
        np.testing.assert_allclose(
            score[:, :, 10].ravel(), 0.3 + 1.3 * 0.015 / np.array([1, 4])
        )
        np.testing.assert_allclose(score[:, 0, 7:9], [[1, 0.3], [1, 0.3]])

    def test_scores_and_thresholds(self):
        s = np.zeros((3, 2, 6, 12, 8, 11))
        s[..., 2] = 1
        s[..., [2, 7], 7] = 16.0
        s[..., 1:, 1] = 0.1
        s[1, :, :, 0:12, 5, 1] = 0.00009
        s[2, :, :, :, 1, 1] = 0.0008
        s[..., 10] = s[..., 1]
        _, f = a.summarize(s)
        np.testing.assert_array_equal(f, [[1, 1, 1], [1, 1, 0], [0, 1, 1]])

    def test_risk_uses_no_truth(self):
        p = np.array([[0.5, 0.1, 0.1, 0.3], [0.25, 0.25, 0.25, 0.25]])
        u = np.array([[0.0, 1.0], [1.0, 0.0]])
        expected, selection, loss = a.current(u, p, u, 0.03)
        other, other_selection, other_loss = a.current(u, p, 1 - u, 0.03)
        np.testing.assert_array_equal(expected, other)
        np.testing.assert_array_equal(selection, other_selection)
        self.assertFalse(np.array_equal(loss, other_loss))
        np.testing.assert_allclose(
            (p * loss[..., 1]).sum(1), expected, rtol=0, atol=1e-12
        )
