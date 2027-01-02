"""Trust windows must reset between environments and ignore future evidence."""

import unittest

import numpy as np
import rtm_retention_likelihood_score as likelihood


class LocalLikelihoodChecks(unittest.TestCase):
    def test_restart(self):
        z = np.ones((2, 2, 6))
        z[0, 0, 0] = 2
        z[0, 1, 5] = 4
        z[1, 1, 1] = 8
        current, recent, cumulative = likelihood.windows(z)
        np.testing.assert_allclose(
            recent / np.log(2), [[-1, -1, -1, -1, 0, 2], [0, 3, 3, 3, 3, 0]]
        )
        np.testing.assert_allclose(cumulative[:, -1] / np.log(2), [1, 3])
        np.testing.assert_allclose(current[:, 0] / np.log(2), [-1, 0])
        for end in range(1, 7):
            np.testing.assert_array_equal(
                likelihood.windows(z[..., :end])[1], recent[..., :end]
            )

    def test_zero(self):
        with self.assertRaises(AssertionError):
            likelihood.windows(np.zeros((2, 8)))
        result = likelihood.stable.ratio(np.array([0.0, 0.25]), np.array([0.0, 0.5]))
        np.testing.assert_allclose(result, [0.0, 2 / 3])
