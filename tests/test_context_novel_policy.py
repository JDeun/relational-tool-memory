"""Synthetic checks for the frozen second-block evaluation."""

import unittest

import numpy as np
import rtm_context_novel_plan as plan
import rtm_context_novel_score as score


class TestNovelPolicy(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(101)
        self.n = len(plan.gate.ARMS)
        self.q = rng.random((3, 2, self.n, 48))
        self.q[2] = self.q[0]
        self.selected = plan.gate.GRID[rng.integers(15, size=(2, self.n))]
        self.selected[:, 0] = [0, 0.25]
        self.selected[:, 1] = [0, 0]

    def test_no_adjustment_and_exact_restoration(self):
        vals = plan.schedules(self.q, self.selected)
        for key in ("mask", "ranking", "forecast"):
            v = vals[key]
            np.testing.assert_array_equal(v[:, 0], v[:, 2])
            np.testing.assert_array_equal(v[0, :, :, 1], v[0, :, :, plan.gate.BASE])
            np.testing.assert_array_equal(v[0, :, :, 0], v[1, :, :, 0])
            np.testing.assert_array_equal(v[2, :, :, 0], v[0, :, :, plan.gate.BASE])
        np.testing.assert_array_equal(
            vals["mask"], np.argsort(vals["ranking"], axis=-1) < 12
        )
        self.q[2, 0, 0, 0] = 1 - self.q[0, 0, 0, 0]
        with self.assertRaises(AssertionError):
            plan.schedules(self.q, self.selected)

    def test_weighted_paired_differences_and_guard(self):
        prob = np.broadcast_to(self.q[:2], (4, 2, 2, self.n, 48))
        y = np.tile([1, 1, 0, 0], 12)
        cost = np.full_like(prob, 0.20)
        cost[:, 0, :, 0, :] = 0.1
        cost[:, 1, :, 0, :] = 0.206
        cost[:, 1, 1, 0, :] = 0.204
        result = score.compare(cost, prob, y)
        np.testing.assert_allclose(
            result["pre"][:, 2],
            (0.75 * (prob[:, 0] - y) ** 2 + 0.25 * (prob[:, 1] - y) ** 2).mean(-1),
        )
        np.testing.assert_allclose(
            result["delta"][:, 2, 0, 1:], 0.2 - 0.1 * 0.75 - 0.206 * 0.25
        )
        self.assertTrue(result["unique"].all())
        self.assertFalse(result["adopt"][:, 0].any())
        self.assertTrue(result["adopt"][:, 1].all())
        cost[:, :, :, 1, :] = cost[:, :, :, 0, :]
        self.assertFalse(score.compare(cost, prob, y)["unique"].any())
