import unittest

import numpy as np
from rtm_repair_memotimemix_opt import mix


class TimeMixTests(unittest.TestCase):
    def test_asymmetric_crossing_and_lexicographic_tie(self):
        r = np.zeros((1, 2, 28))
        r[0, :, 1] = r[0, :, 3] = (0.25, 0.75)
        r[0, :, 2] = r[0, :, 5] = (1, 0)
        result = mix(r)
        np.testing.assert_array_equal(result["arms"], [[1, 2]])
        np.testing.assert_allclose(result["weight"], [2 / 3])
        np.testing.assert_allclose(result["value"], [0.5])

    def test_global_tie_preserves_selected_value(self):
        r = np.zeros((3, 2, 28))
        r[:, :, 0] = (1, 0)
        r[:, :, 1] = (0, 1)
        r[:, :, 8] = 0.5 - np.array([2e-12, 8e-13, 0])[:, None]
        r[1:, :, 9] = 0.5
        z = mix(r)
        np.testing.assert_array_equal(z["arms"], [[0, 1], [8, 8], [8, 8]])
        np.testing.assert_array_equal(z["weight"], [0.5, 1, 1])
        np.testing.assert_array_equal(z["value"], [0.5, 0.5 - 8e-13, 0.5])

    def test_same_side_and_equal_worlds(self):
        r = np.zeros((2, 2, 28))
        r[0, :, 7] = (0.1, 0.9)
        r[0, :, 27] = (0.3, 0.4)
        with np.errstate(all="raise"):
            z = mix(r)
        np.testing.assert_array_equal(z["arms"], [[27, 27], [0, 0]])
        np.testing.assert_array_equal(z["weight"], [1, 1])
        np.testing.assert_array_equal(z["value"], [0.3, 0])

    def test_random_against_dual_bound(self):
        # The dual chooses the world probability minimizing the upper
        # envelope of all pure reward lines. Check all line intersections.
        r = np.random.default_rng(8329).random((32, 2, 28))
        z = mix(r)
        for rewards, arms, w, value in zip(
            r, z["arms"], z["weight"], z["value"], strict=True
        ):
            first, second = rewards
            slopes = first - second
            i, j = np.triu_indices(28, 1)
            points = (second[j] - second[i]) / (slopes[i] - slopes[j])
            p = np.r_[0, 1, points[(points > 0) & (points < 1)]]
            upper = (second + p[:, None] * slopes).max(axis=1).min()
            self.assertAlmostEqual(upper, value, delta=1.01e-12)
            self.assertTrue(0 < w <= 1)
            outcome = rewards[:, arms] @ [w, 1 - w]
            self.assertAlmostEqual(outcome.min(), value, delta=1e-15)

    def test_invalid_rewards(self):
        r = np.zeros((1, 2, 28))
        for bad in (r[:, 0], r.astype(np.float32), r + np.nan, r - 0.1, r + 1.1):
            with self.assertRaises(ValueError):
                mix(bad)
