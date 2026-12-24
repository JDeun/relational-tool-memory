"""Synthetic shared-selector ceilings, with no experimental inputs."""

import unittest

import numpy as np
from rtm_repair_memodaytickcap_score import count


class TickCap(unittest.TestCase):
    def setUp(self):
        self.scores = np.zeros((2, 26, 3, 16, 16), np.float32)
        self.tick = np.full((2, 2, 2, 32), 4, np.uint8)
        self.truth = np.full((2, 2, 32), -1, np.int8)
        self.labels = np.zeros((16, 16, 2), np.uint8)

    def evaluate(self):
        return count(self.scores, self.tick, self.truth, self.labels)

    def test_pool_before_selecting(self):
        self.labels[0, 0, 0] = 1
        self.truth[..., 0] = 1
        self.scores[0, [1, 12], :, 0, 0] = 1
        # One item in context 0. Both strengths win at site 0 and lose at 16.
        # Regime 0 partly separates them by tick. Regime 1 always ties.
        self.tick[:, 0, :, 0] = 0
        self.tick[0, 0, 0, 0] = 8
        self.tick[:, 0, :, 16] = 8
        self.tick[0, 0, 0, 16] = 0
        result = self.evaluate()
        np.testing.assert_array_equal(
            result["net"][0, 0, 0, 0], [[2, 2], [0, 0], [-2, -2]]
        )
        np.testing.assert_array_equal(result["wins"], [[2, 0], [0, 0]])
        np.testing.assert_array_equal(result["blindWins"], 0)
        np.testing.assert_array_equal(result["oracleWins"], [[4, 4], [0, 0]])
        for key, raw in (
            ("upper", "wins"),
            ("blind", "blindWins"),
            ("oracle", "oracleWins"),
        ):
            self.assertEqual(result[key].dtype, np.float64)
            self.assertEqual(result[raw].dtype, np.int64)
            np.testing.assert_array_equal(result[key], result[raw] / 4)

    def test_choose_by_item_and_threshold(self):
        # All answers false. Hard and double each win on two different items,
        # both lose on the fifth. Common off removes that loss.
        self.scores[1, 14, 1, 9, :2] = 1
        self.scores[1, 19, 1, 9, 2:4] = 1
        self.scores[1, [1, 12], 1, 9, 4] = 1
        result = self.evaluate()
        for key in ("upper", "blind", "oracle"):
            np.testing.assert_array_equal(result[key], [[0, 0], [8, 8]])
        np.testing.assert_array_equal(
            result["excluded"], [[True, True], [False, False]]
        )

    def test_malformed_inputs(self):
        for array, value in (
            (self.scores, np.nan),
            (self.tick, 5),
            (self.labels, 2),
            (self.truth, 0),
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                old = array.flat[0]
                array.flat[0] = value
                self.evaluate()
            array.flat[0] = old


if __name__ == "__main__":
    unittest.main()
