"""Regression tests for postponing a check and assessing recovery separately."""

import unittest

import numpy as np
import rtm_repair_timing_correct as correct
import rtm_repair_timing_detail as detail


class TimingTests(unittest.TestCase):
    def test_hold_ticket(self):
        f = correct.train.inputs(np.array([0.5]))
        future = np.array([np.full(129, 2.0), np.full(129, 1.0)])
        spent, delay, buy = correct.estimates(f, future, False)
        np.testing.assert_allclose(spent, 2.5)
        np.testing.assert_allclose(delay, 1.5)
        np.testing.assert_allclose(buy, 2.14)
        spent, delay, buy = correct.estimates(f, future, True)
        np.testing.assert_allclose(spent, delay)
        np.testing.assert_allclose(buy, 1.14)

    def test_exact_solver(self):
        p = np.array([0.0, 0.22, 0.7, 1.0])
        weight = np.array([0.25, 0.05, 0.2, 0.5])
        v, s = correct.solve(p, weight)
        ref, grid = correct.independent.solve(p, weight, 12)
        detail.close(v, ref)
        detail.close(s, grid)
        plans = correct.policies(p, v)
        for i, h in enumerate([12, 4]):
            np.testing.assert_array_equal(
                plans[i, :3], grid[h - 1 : h - 4 : -1] > 1e-12
            )
        self.assertTrue(plans[:, 3].all())

    def test_tie_is_delayed(self):
        x = correct.policies(np.array([0.14]), np.zeros((13, 2, 129)))
        self.assertFalse(x[0, 0, 0, -1])
        self.assertTrue(x[0, 3, 0, -1])

    def test_no_second_inspection(self):
        k = np.zeros((3, 2, 4, 2, 1, 2, 1))
        k[:, :, :3, :, :, 0, :] = 1
        k[:, :, 3, :, :, 1, :] = 1
        rate = np.zeros((3, 2, 4, 2, 1))
        rate[:, :, :, 1] = 1
        detail.budget(k, rate)
        rate[0, 1, 1, 0] = 1
        with self.assertRaises(AssertionError):
            detail.budget(k, rate)
        rate[0, 1, 1, 0] = 0
        rate[0, 1, 2, 1] = 0
        with self.assertRaises(AssertionError):
            detail.budget(k, rate)

    def test_recovery_veto(self):
        x = np.full((2, 2, 4, 6, 2, 2, 11), 0.4)
        x[:, :, 0, :2, ..., 0] = 0.393
        x[:, :, 0, 3, ..., 0] = 0.41
        self.assertTrue(detail.scores(x)["distinct"].all())
        x[0, 0, 0, 3, 0, 0, 0] = 0.4101
        self.assertEqual(detail.scores(x)["passed"].sum(), 15)
        x[:, :, 0, :2, ..., 9] = 0.393
        self.assertFalse(detail.scores(x)["distinct"].any())

    def test_other_tool_changed(self):
        a = np.zeros((8, 64, 3, 2, 129))
        a[6, 18, 1, 1, 0] = 0.1
        with self.assertRaises(AssertionError):
            detail.isolation(a, 12)
