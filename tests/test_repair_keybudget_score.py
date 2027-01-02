import unittest

import numpy as np
import rtm_repair_keybudget_score as s


class Compare(unittest.TestCase):
    def setUp(self):
        self.route = np.array(list(np.ndindex(40, 2, 2, 2)))
        self.v = np.zeros((2, 128, 2, 2, 6), np.int8)
        self.p = {
            "votes": self.v,
            "threshold": np.array([0.05, 0.01, 0.01, 0.01, 0.01]),
            "passed": np.array([True, True]),
        }
        self.target = (1 - 2 * self.route[64::2, 2, None]) * np.array([1, -1])

    def test_convolution(self):
        self.assertEqual(s.tail(np.zeros(32, int)), 2**32)
        self.assertEqual(s.tail(np.full(32, 32)), 1)
        self.assertEqual(s.tail(np.r_[32, -32, np.zeros(30, int)]), 3 * 2**30)

    def test_perfect(self):
        self.v[..., 0] = self.target[:, None, :]
        r = s.assess(self.route, self.p)
        self.assertTrue(r["internal"].all())
        self.assertTrue((r["points"][..., 0] == 32).all())
        np.testing.assert_allclose(r["adjusted"], 10 / 2**32)

    def test_unbalanced_displays(self):
        self.v[:, :, 0, :, 0] = self.target
        r = s.assess(self.route, self.p)
        self.assertFalse(r["valid"][:, 0].any())
        np.testing.assert_allclose(r["gaps"], 0.25)
        np.testing.assert_allclose(r["display"][0, :, 0], [1, 0.5])

    def test_one_language(self):
        self.v[..., 0] = self.target[:, None, :] * (
            self.route[64::2, 1, None, None] == 0
        )
        r = s.assess(self.route, self.p)
        self.assertFalse(r["valid"][:, 0].any())

    def test_no_calibration_padding(self):
        from unittest.mock import patch

        self.v[:, -1, :, 0, 5] = 1

        def read(route, truth, votes, cross, allow):
            self.assertEqual(votes.shape, (2, 128, 2, 5))
            return votes

        with patch.object(s, "end_to_end", side_effect=read):
            a = s.evaluate(self.route, self.p, None, {"cross": None, "allow": None})
        np.testing.assert_array_equal(a["end"], self.v.mean(2))
