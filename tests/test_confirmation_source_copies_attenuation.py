import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_copies_attenuation as a


class TestTrustFit(unittest.TestCase):
    def test_fit_is_blind_to_held_out_labels(self):
        fold = np.repeat([0, 1], 8)
        matches = np.tile(np.arange(4), 4)
        loss = np.random.default_rng(5754).random((16, 7))
        fit = a.choose(loss, fold, matches)
        for held in (0, 1):
            modified = loss.copy()
            modified[fold == held] *= 1e6
            np.testing.assert_array_equal(
                fit[held], a.choose(modified, fold, matches)[held]
            )
        np.testing.assert_array_equal(
            a.choose(np.ones_like(loss), fold, matches), np.zeros((2, 5))
        )

    def test_missing_condition(self):
        with self.assertRaises(ValueError):
            a.choose(np.zeros((6, 7)), np.repeat([0, 1], 3), np.tile(np.arange(3), 2))

    def test_conditional_brier(self):
        v = {"weights": np.array([[0.6, 0.4]]), "target": np.array([[[0, 1], [1, 0]]])}
        p = np.array([[[0.4, 0.6], [0.5, 0.5]]])
        scores = a.value.weighted(v, p)
        np.testing.assert_allclose(scores[0, 0], [[0.24, 0.6], [0.24, 0.6]])
        np.testing.assert_allclose(scores[0, 1], [[0.25, 0.5], [0.25, 0.5]])
        with self.assertRaises(ValueError):
            a.value.weighted(v, p * 3)
