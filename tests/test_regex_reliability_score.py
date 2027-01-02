"""Replay R5783 costs without calling the target engine a second time."""

import unittest

import numpy as np
import rtm_regex_reliability_score as s


class NativeScore(unittest.TestCase):
    def test_delivered_inputs_and_targets(self):
        with (
            np.load(s.DEST.with_suffix(".npz")) as score,
            np.load(s.pred.DEST.with_suffix(".npz")) as pred,
            np.load(s.pred.regex.DEST.with_suffix(".npz")) as dev,
        ):
            self.assertEqual(score["outputs"].shape, (8, 7, 6))
            truth = score["outputs"] != ""
            np.testing.assert_array_equal(truth, score["truth"])
            expected = np.broadcast_to(dev["signatures"][:, :, None], truth.shape)
            np.testing.assert_array_equal(truth, expected)
            for i, j, k in np.argwhere(truth):
                self.assertIn(score["outputs"][i, j, k], pred["targets"][j, k, 1])
            # Independent arithmetic over all 42 target strings per environment.
            for policy in range(3):
                for old, current in np.ndindex(8, 8):
                    p = dev["forecast"][policy, old, current]
                    brier = (
                        sum(
                            (p[i] - int(truth[current, i, j])) ** 2
                            for i, j in np.ndindex(7, 6)
                        )
                        / 42
                    )
                    count = sum(
                        int(q >= 0) for q in dev["queries"][policy, old, current]
                    )
                    self.assertAlmostEqual(
                        brier + 0.02 * count, score["perPair"][policy, old, current, 0]
                    )

    def test_all_history_costs(self):
        with (
            np.load(s.DEST.with_suffix(".npz")) as score,
            np.load(s.pred.DEST.with_suffix(".npz")) as pred,
        ):
            order = score["order"]
            self.assertEqual(len(np.unique(order)), 2048)
            rates = score["path"][order, 32]
            same = np.eye(8, dtype=bool).reshape(-1)
            weights = np.where(same, rates[:, None] / 8, (1 - rates[:, None]) / 56)
            loss = weights @ score["perPair"][..., 0].reshape(3, 64).T
            expected = loss[np.arange(2048), pred["choices"][:, 0]]
            np.testing.assert_allclose(
                expected, score["obs"][:, :, order, 0], atol=1e-12, rtol=0
            )
            np.testing.assert_allclose(
                loss.min(1), score["ideal"][order], atol=1e-12, rtol=0
            )
            self.assertTrue(score["restored"].all())
            self.assertEqual(int(score["candidate"]), 3)
            np.testing.assert_allclose(
                score["gain"],
                score["means"][:, :, 0] - score["means"][:, 3:4, 0],
                atol=1e-12,
                rtol=0,
            )
