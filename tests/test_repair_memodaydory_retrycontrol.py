"""Label-free exercises for the fixed-budget Dory control."""

import unittest

import numpy as np
from rtm_repair_memodaydory_retrycontrol import compare, distribution


class Retry(unittest.TestCase):
    def setUp(self):
        self.hits = np.zeros((2, 4, 4, 8), bool)
        self.pick = np.zeros((4, 4), np.int64)

    def test_one_possible_rescue_per_batch(self):
        self.hits[1, :, :, 0] = True
        out = compare(self.hits, self.pick)
        np.testing.assert_array_equal(
            out["gainHistogram"][0], [0, 0, 0, 0, 2401, 1372, 294, 28, 1]
        )
        np.testing.assert_array_equal(out["randomTiesOrBeats"], [1] * 4)
        np.testing.assert_array_equal(out["randomPairTiesOrBeats"], [4096, 4096])
        np.testing.assert_array_equal(out["expectedRandom"], [0.5] * 4)

    def test_necessary_budget_shortfall(self):
        self.hits[1] = True
        out = compare(self.hits, self.pick)
        np.testing.assert_array_equal(out["fixedTwoShortfallEvenWithOracle"], [28] * 4)
        np.testing.assert_array_equal(out["avoidableMisses"], [0] * 4)
        np.testing.assert_array_equal(out["randomTiesOrBeats"], [4096] * 4)

    def test_harm_and_heterogeneous_arms(self):
        self.hits[0, 3, :, 0] = True
        self.hits[1, 2, :, :2] = True
        out = compare(self.hits, self.pick)
        np.testing.assert_array_equal(out["avoidableMisses"], [0, 0, 0, 4])
        np.testing.assert_array_equal(out["rtmMinusDirect"], [0, -4])
        np.testing.assert_array_equal(out["randomPairTiesOrBeats"], [4096, 4096])
        self.pick[3] = 1
        self.pick[2] = 2
        new = compare(self.hits, self.pick)
        np.testing.assert_array_equal(new["rtmMinusDirect"], [4, 4])
        np.testing.assert_array_equal(new["randomPairTiesOrBeats"], [7**4, 6**4])

    def test_malformed(self):
        self.pick[2, 0] = -1
        with self.assertRaises(ValueError):
            compare(self.hits, self.pick)
        with self.assertRaises(ValueError):
            distribution(np.ones((4, 8)) * 2)
        with self.assertRaises(ValueError):
            distribution(np.ones((3, 8)))
