"""Crossed histories must preserve policy clusters, usage and selection thresholds."""

import unittest

import numpy as np
import rtm_repair_memodaygatecross_score as s


class TestCross(unittest.TestCase):
    def setUp(self):
        self.by = np.zeros((64, 4, 32, 4, 5), np.int64)
        self.w = np.ones((64, 32), np.int64)
        self.w[:, :4] = 9

    def test_all_ties(self):
        self.by.fill(320)
        x = s.grade(self.by, self.w)
        np.testing.assert_array_equal(x["primary"], 160)
        np.testing.assert_array_equal(x["crossCI"], 0)
        self.assertFalse(x["candidate"])

    def test_single_policy_does_not_replicate(self):
        self.by[:, :3, 0, 0, 2] = 256
        x = s.grade(self.by, self.w)
        np.testing.assert_array_equal(x["historyCI"][0], [18, 18])
        self.assertEqual(x["crossCI"][0, 0], 0)
        self.assertFalse(x["signal"][0])
        self.assertFalse(x["candidate"])
        np.testing.assert_array_equal(x["exceptions"], 0)

    def test_thresholds(self):
        self.by[..., 0, 2] = 16
        self.by[..., 0, 1] = 14
        self.by[:, 3] = 0
        x = s.grade(self.by, self.w)
        np.testing.assert_array_equal(x["effect"], [1, 0, 8, 8, 7, -8, 8])
        np.testing.assert_array_equal(x["signal"], [True, False])
        self.assertTrue(x["candidate"])
        self.by[..., 3, 2] = 1
        self.assertFalse(s.grade(self.by, self.w)["candidate"])

    def test_demand_error(self):
        self.w[0, 0] = 1
        with self.assertRaises(ValueError):
            s.grade(self.by, self.w)

    def test_misaligned(self):
        with self.assertRaises(ValueError):
            s.evaluate(self.by, self.by, self.by, self.by)
