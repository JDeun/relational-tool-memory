"""Unit examples for R2256–2259."""

import unittest

import numpy as np
import rtm_carry_online_current_opportunity as test


class OpportunityChecks(unittest.TestCase):
    def test_ordinal_and_no_call(self):
        steps = np.arange(16).reshape(2, 8)
        c, t = test.schedule(steps, np.zeros((2, 2), int), np.array([[3, -1], [0, 5]]))
        np.testing.assert_array_equal(t[0], [[3, 64], [8, 13]])
        np.testing.assert_array_equal(t[1:, :, 1], steps.T)
        np.testing.assert_array_equal(c[1:, 0, 0], np.arange(8))

    def test_delay_correction_and_last_request(self):
        start = np.array([[[60, 60, 62, 61, 1]]])
        choice = np.array([[[0, 0, 0, 0, -1]]])
        flips = np.array([[0, 1, 0, 0, 0]])
        q = np.ones((*start.shape, 64))
        q[0, 0, 0, 62] = 1e-13
        use, ok = test.opportunities(0, q, start, choice, flips)
        np.testing.assert_array_equal(use.sum(-1), [[[2, 0, 0, 1, 0]]])
        np.testing.assert_array_equal(ok.sum(-1), [[[1, 0, 0, 1, 0]]])
        self.assertTrue(ok[0, 0, 3, 63])

    def test_counts_histories_once(self):
        mask = np.array([[True, False], [False, False]])
        active = np.ones((2, 9, 2), bool)
        self.assertEqual(
            test.coverage(active, mask), {"histories": 1, "weightedRequests": 1.0}
        )
