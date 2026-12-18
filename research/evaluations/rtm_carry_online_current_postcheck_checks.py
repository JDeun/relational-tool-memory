"""Checks for the post-arrival exposure, response and decision rules."""

import unittest

import numpy as np
import rtm_carry_online_current_postcheck_score as score
import torch

data = score.data


class PostCheck(unittest.TestCase):
    def test_selection(self):
        x = np.zeros((1, 9, 8, 2, 8))
        x[0, :3, 2, 0, 5] = 0.25
        x[0, 0, 3, 0, 5] = 0.9
        x[0, 3, 7, 0, 5] = 0.5
        flips = np.array([[0, 4, 2, 0, 0, 0, 0, 0, 0]])
        choices, lag, wrong = data.select(
            x, 0.25, np.array([[2, 3, 4, 5, 10, 19, 20, 62]]), flips
        )
        np.testing.assert_array_equal(choices[0, :5], [2, 2, 2, 7, -1])
        np.testing.assert_array_equal(wrong[0, :5], [0, 1, 0, 0, 0])
        u = np.full((1, 9, 64), 0.5)
        v, use = data.features(x, choices, lag, wrong, u, u, u, u)
        self.assertEqual(use.sum(), 116)
        self.assertFalse(v[~use].any())
        np.testing.assert_array_equal(v[use][:, 0, 5], 0.25)
        np.testing.assert_allclose(v[use][:, 1, 5], 0.0)

    def test_strength(self):
        p = torch.tensor([0.2, 0.2, 0.2, 0.2, 0.8])
        q = torch.tensor([0.6, 0.6, 0.6, 0.9, 0.1])
        s = torch.tensor([-100.0, 0.0, 100.0, 100.0, 100.0])
        torch.testing.assert_close(
            score.fit.predict(p, q, s), torch.tensor([0.2, 0.6, 1.0, 1.0, 0.0])
        )

    def test_selection_criteria(self):
        rows = {
            k: {
                "all": {"bounds": [0.01, 0.02]},
                "returnedRule": {"bounds": [0.01, 0.03]},
            }
            for k in score.NAMES[1:]
        }
        rows["none"] = {k: {"mean": 0.0} for k in score.previous.PROTECT}
        self.assertTrue(all(score.gates(rows).values()))
        rows["rotate"]["all"]["bounds"][0] = 0
        rows["relationOff"]["returnedRule"]["bounds"][0] = 0
        rows["none"]["novel"]["mean"] = -1e-7
        self.assertFalse(any(score.gates(rows).values()))
