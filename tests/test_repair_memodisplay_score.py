import unittest

import numpy as np
import rtm_repair_memodisplay_score as s


class TestSingle(unittest.TestCase):
    def test_pair_bias(self):
        v = np.zeros((2, 4, 1024, 10), np.int8)
        v[..., 0] = 1
        v[..., 1] = s.target()
        y = s.evaluate(
            {"vote": v}, {"single": np.full((2, 3), 0.5), "expected": np.ones((2, 20))}
        )
        np.testing.assert_array_equal(y["overall"][:, :2], [[0.5, 1.0]] * 2)
        np.testing.assert_array_equal(y["disagree"][:, :2], [[1.0, 0.0]] * 2)
        np.testing.assert_array_equal(y["language"][..., 1], 1.0)
        np.testing.assert_array_equal(y["p"], 2 / 65536)
        np.testing.assert_array_equal(y["adjusted"], 8 / 65536)
        self.assertTrue(y["passed"].all())

    def test_tie(self):
        v = np.zeros((2, 4, 1024, 10), np.int8)
        y = s.evaluate(
            {"vote": v}, {"single": np.full((2, 3), 0.5), "expected": np.ones((2, 20))}
        )
        np.testing.assert_array_equal(y["disagree"], 0.0)
        self.assertFalse(y["passed"].any())
        v[..., 0] = s.target()
        with self.assertRaises(AssertionError):
            s.evaluate({"vote": v}, {"single": np.full((2, 3), 0.5)})
