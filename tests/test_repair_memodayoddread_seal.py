"""Synthetic checks of the signed-source projection and its exceptions."""

import unittest

import numpy as np
from rtm_repair_memodayoddread_seal import project


def sample():
    rng = np.random.default_rng(457)
    scores = rng.normal(size=(15, 3, 3, 16, 16)).astype(np.float32)
    prob = rng.random((16, 16))
    prob[0, :5] = [0.0, np.nextafter(0.5, 0.0), 0.5, np.nextafter(0.5, 1.0), 1.0]
    return scores, prob


class OddReadSeal(unittest.TestCase):
    def test_signs_threshold_and_identity(self):

        scores, prob = sample()
        original, weights = scores.copy(), prob.copy()
        result = project(scores, prob)
        np.testing.assert_array_equal(scores, original)
        np.testing.assert_array_equal(prob, weights)
        self.assertEqual(result.shape, scores.shape)
        self.assertEqual(result.dtype, np.float32)
        expected = original.copy()
        for arm, bank in np.ndindex(15, 3):
            if arm == 7:
                continue
            low, _, high = original[arm, bank]
            odd = (high - low) / 2
            selected = weights >= 0.5
            expected[arm, bank, 0][selected] = -odd[selected]
            expected[arm, bank, 2][selected] = odd[selected]
        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(result[7], original[7])
        np.testing.assert_array_equal(result[:, :, 1], original[:, :, 1])

    def test_invalid_shapes_and_scores(self):

        scores, prob = sample()
        for s, p in (
            (scores[:-1], prob),
            (scores[:, :, ::2], prob),
            (scores, prob[:, 0]),
        ):
            with self.assertRaises(ValueError):
                project(s, p)
        for value in (np.nan, np.inf, -np.inf):
            scores[7, 2, 1, 0, 0] = value
            with self.assertRaises(ValueError):
                project(scores, prob)

    def test_invalid_probabilities(self):

        scores, prob = sample()
        for value in (-0.01, 1.01, np.inf, -np.inf, np.nan):
            prob[0, 0] = value
            with self.assertRaises(ValueError):
                project(scores, prob)
