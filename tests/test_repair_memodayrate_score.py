import unittest

import numpy as np
import rtm_repair_memodayrate_score as score
import rtm_repair_memodayrate_verify as audit
from test_repair_memodayrate_verify import capture


class TestRateScore(unittest.TestCase):
    def setUp(self):
        self.raw = [capture(), capture()]
        self.pred = np.zeros((2, 5, 4, 64, 4), dtype=np.int64)
        self.target = np.zeros((4, 64, 4), dtype=np.int64)

    def test_thresholds(self):
        self.pred[:, [0, 2, 3], 0, :2] ^= 1
        got = score.summarize(self.raw, self.pred, self.target)
        audit.check(self.raw, {"pred": self.pred}, self.target, got)
        self.assertTrue(got["passed"].all() and got["unique"].all())
        self.raw[0]["setupMs"][1] += 1
        self.pred[1, 2, 0, 0, 0] = 0
        result = score.summarize(self.raw, self.pred, self.target)
        np.testing.assert_array_equal(result["passed"], [False, True])
        np.testing.assert_array_equal(result["unique"], [True, False])

    def test_energy_monotone(self):
        self.raw[1]["mJ"][2, 0, 1] = 0
        with self.assertRaises(ValueError):
            score.summarize(self.raw, self.pred, self.target)

    def test_undefined(self):
        self.pred[0, 0] = 1
        with self.assertRaises(ValueError):
            score.summarize(self.raw, self.pred, self.target)
