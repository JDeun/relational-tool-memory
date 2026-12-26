"""Synthetic paired scores and one family of ten directional comparisons."""

import unittest

import numpy as np
import rtm_repair_apimemo_score as s


class Score(unittest.TestCase):
    def setUp(self):
        self.v = np.zeros((2, 32, 2, 2, 17), np.int8)
        self.z = {
            "votes": self.v,
            "passed": np.array([True, True]),
            "control": np.array([0, 1, 2, 3, 15]),
            "threshold": np.array([0.05, 0.01, 0.01, 0.01, 0.01]),
        }

    def test_domains_omission_and_holm(self):
        self.v[:, :8, :, :, 4] = [1, -1]
        r = s.evaluate(self.z)
        np.testing.assert_array_equal(r["score"][:, :8, 4], 8)
        np.testing.assert_array_equal(r["score"][:, 8:, 4], 4)
        np.testing.assert_array_equal(r["domains"][0, :, 4], [0.75, 0.5])
        np.testing.assert_array_equal(r["lang"][..., 4], 0.625)
        np.testing.assert_array_equal(r["diff"][:, :8], 4)
        np.testing.assert_array_equal(r["omitted"][:, :8], 7 / 62)
        np.testing.assert_array_equal(r["omitted"][:, 8:], 8 / 62)
        np.testing.assert_array_equal(r["exceed"], 2**24)
        np.testing.assert_array_equal(r["adjusted"], 10 / 256)
        np.testing.assert_array_equal(r["valid"], True)

    def test_language_and_physical_gates(self):
        self.v[:, :, 0, :, 4] = [1, -1]
        self.z["passed"][1] = False
        r = s.evaluate(self.z)
        np.testing.assert_array_equal(r["valid"][0], [False, True, True, True, True])
        np.testing.assert_array_equal(r["valid"][1], False)

    def test_ties_and_fixed_controls(self):
        r = s.evaluate(self.z)
        np.testing.assert_array_equal(r["score"], 4)
        np.testing.assert_array_equal(r["exceed"], 2**32)
        np.testing.assert_array_equal(r["valid"], False)
        self.z["control"][-1] = 16
        with self.assertRaises(ValueError):
            s.evaluate(self.z)


if __name__ == "__main__":
    unittest.main()
