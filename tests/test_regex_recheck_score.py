"""Verify accounting, visibility and pairing without repeating the 4,096 native calls."""

import unittest

import numpy as np
import rtm_regex_recheck_score as s


class TestRecheckScore(unittest.TestCase):
    def test_skipped_query_is_blind(self):
        decisions = np.array([[[[0, 1]]]])
        with self.assertRaisesRegex(ValueError, "hidden reply"):
            s.evaluate(
                decisions, np.zeros((1, 1, 1), bool), None, None, None, None, None, None
            )

    def test_swapped_reply_is_used(self):
        actions = np.array([[[[0, 1]], [[0, 1]]]])
        outcome = s.evaluate(
            actions,
            np.ones((1, 2, 1), bool),
            np.array([[1, 0]]),
            np.array([0.75]),
            np.array([1.0]),
            np.array([[0.1, 0.7], [0.5, 0.8]]),
            0.02,
            [4],
        )
        np.testing.assert_allclose(outcome, 0.255, atol=1e-13)

    def test_actual_replay(self):
        with (
            np.load(s.DEST.with_suffix(".npz")) as v,
            np.load(s.plan.DEST.with_suffix(".npz")) as plan,
        ):
            np.testing.assert_array_equal(v["output"], plan["expected"])
            np.testing.assert_array_equal(v["decoded"], np.tile([0, 1], (2048, 1)))
            actions = plan["following"]
            path = v["path"][v["order"]]
            prior = path[:, 31]
            p = path[:, 32]
            costs = v["costs"]
            for j, n in enumerate((1, 4, 16)):
                first = actions[:, :, :, j, :, :, 0]
                second = actions[:, :, :, j, :, :, 1]
                mix = prior * (p * costs[0, second] + (1 - p) * costs[1, second])
                mix += (1 - prior) * (p * costs[0, first] + (1 - p) * costs[1, first])
                mix += plan["verify"][:, :, :, j] * 0.02 / n
                np.testing.assert_allclose(
                    v["loss"][:, :, :, j][..., v["order"]], mix, atol=1e-12, rtol=0
                )
            means = v["meanLoss"]
            np.testing.assert_allclose(
                means[:, :, :, 0, 1] - means[:, :, :, 2, 1], 0.01875, atol=1e-12
            )
            np.testing.assert_allclose(
                means[:, :, :, 0, 0], means[:, :, :, 2, 0], atol=1e-12
            )
            np.testing.assert_allclose(
                v["gain"], means[..., :2] - means[..., 2:], atol=1e-12, rtol=0
            )
            np.testing.assert_array_equal(
                v["passed"], (v["gain"][:, 0, 0, 2] >= 0.0001).all(-1)
            )
