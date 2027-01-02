"""Synthetic bounds for the gain from observing SQL evidence."""

import unittest

import numpy as np
from rtm_repair_memodaypriorcap_score import count

eq = np.testing.assert_array_equal


class PriorCap(unittest.TestCase):
    def setUp(self):
        self.scores = np.zeros((2, 26, 3, 16, 16), np.float32)
        self.hard = np.zeros((2, 2, 2, 32), np.uint8)
        self.prior = np.zeros_like(self.hard)
        self.truth = np.ones((2, 2, 32), np.int8)
        self.labels = np.ones((16, 16, 2), np.uint8)

    def evaluate(self):
        return count(self.scores, self.hard, self.prior, self.truth, self.labels)

    def test_pool_over_sites_truth_and_ticks_before_selecting(self):
        self.scores[0, 1, 2, 0, 0] = 1
        self.scores[0, 12, 1, 0, 0] = 1
        # Regime 0 has opposite target sides at two sites for the same item.
        self.labels[0, 0, 1] = 0
        self.truth[..., 16] = -1
        self.hard[:, 0, :, [0, 16]] = 8
        # Regime 1 rewards different strengths in different twin histories.
        self.hard[:, 1, 0, 0] = 8
        self.hard[:, 1, 1, 0] = 4
        result = self.evaluate()
        eq(result["net"].shape, (2, 2, 16, 16, 2))
        eq(result["net"][0, :, 0, 0], [[0, 0], [2, 2]])
        eq(result["changed"], [8, 4])
        eq(result["upper"], [[0, 0.5], [0, 0]])
        eq(result["oracle"], [[1, 1], [0, 0]])
        for key in ("changed", "net"):
            eq(result[key].dtype, np.int64)
        for key in ("upper", "oracle"):
            eq(result[key].dtype, np.float64)

    def test_shared_off_and_exact_threshold(self):
        self.hard[..., 9] = self.hard[..., 25] = 8
        self.scores[1, 1, 2, 9, :2] = 1
        self.scores[1, 12, 2, 9, 2:4] = 1
        # At item 4 the prior is correct for both active strengths. Off ties.
        self.scores[1, [1, 12], 0, 9, 4] = 1
        result = self.evaluate()
        eq(result["net"][1, 0, 9, 4], [-8, -8])
        eq(result["upper"], [[0, 0], [8, 8]])
        eq(result["upper"], result["oracle"])
        eq(result["excluded"], [[True, True], [False, False]])
        self.hard[0, 1, 0, 9] = 0
        result = self.evaluate()
        eq(result["upper"][1], [8, 7])
        eq(result["excluded"][1], [False, True])

    def test_matching_ticks_and_reversing_source_choices(self):
        self.prior[..., 0] = 8
        self.hard[..., 0] = 8
        self.scores[:, 1, 2, 0] = 1
        same = self.evaluate()
        for key in ("net", "upper", "oracle", "changed"):
            eq(same[key], 0)
        self.hard[1, 0, 0, 0] = 0
        bad = self.evaluate()
        eq(bad["net"][:, 0, 0, :, 0], -1)
        eq(bad["oracle"], 0)
        self.hard, self.prior = self.prior, self.hard
        good = self.evaluate()
        eq(good["net"], -bad["net"])
        eq(good["changed"], [1, 0])
        eq(good["upper"], [[4, 0], [4, 0]])

    def test_invalid_inputs(self):
        for arr, value in (
            (self.hard, 3),
            (self.prior, 7),
            (self.labels, 2),
            (self.truth, 0),
            (self.scores, np.inf),
        ):
            old = arr.flat[0]
            arr.flat[0] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.evaluate()
            arr.flat[0] = old
        self.prior = self.prior.astype(float)
        with self.assertRaises(ValueError):
            self.evaluate()
