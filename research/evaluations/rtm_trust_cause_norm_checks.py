"""Boundary cases for rank statistics, normalization and absolute path corrections."""

import unittest

import numpy as np
import rtm_trust_cause_norm_score as score
import torch

trial = score.trial


class Normalization(unittest.TestCase):
    def test_ranks(self):
        x = np.array([10.0, 5.0, 10.0, 2.0, 5.0, 5.0])
        np.testing.assert_array_equal(trial.study.ranks(x), [5.5, 3, 5.5, 1, 3, 3])

    def test_two_writes(self):
        x = torch.zeros(2, 3, 24, dtype=torch.float64)
        x[..., :8] = 0.125
        x[:, 1:, 8:10] = torch.tensor([0.03, 0.04], dtype=x.dtype)
        x[:, 1, 16] = -0.01
        x[:, 2, 16] = -0.2
        y = trial.normalize(x)
        self.assertTrue(torch.equal(y[..., :8], x[..., :8]))
        self.assertFalse(y[:, 0, 8:].any())
        np.testing.assert_allclose(y[0, 1, 8:10], [0.6, 0.8])
        np.testing.assert_allclose(y[0, :, 16], [0, -0.2, -1])
        np.testing.assert_allclose(y[1], y[0])

    def test_path_order(self):
        # Opposite signs cancel at equal branch weight but not across distinct paths.
        off = np.full((2, 1, 2), 0.5)
        v = off.copy()
        v[:, 0, 0] = [0, 1]
        w = np.array([[[0, 0.5, 1], [0, 0.5, 1]]])
        result = score.sizes(
            off, v, off, np.array([[True, False]]), w, np.array([0.25, 0.5, 0.25])
        )
        self.assertEqual(result["eligible"]["newMean"], 0.25)
        self.assertEqual(result["all"]["newMean"], 0.125)
        self.assertEqual(result["all"]["larger"], 1)
        self.assertEqual(result["all"]["smaller"], 0)
