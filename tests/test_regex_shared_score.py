"""Independent first-decision and subsequent cost accounting for R5788."""

import unittest

import numpy as np
import rtm_regex_shared_score as trial


class SharedCost(unittest.TestCase):
    def test_every_policy_and_observation(self):
        with (
            np.load(trial.DEST.with_suffix(".npz")) as v,
            np.load(trial.shared.DEST.with_suffix(".npz")) as plan,
        ):
            np.testing.assert_array_equal(v["output"], plan["expected"])
            path = v["path"][v["order"]]
            p = path[:, 31]
            future = path[:, 32]
            paid = plan["verify"]
            first = plan["first"]
            later = plan["later"]
            c2, c3 = v["c2"], v["c3"]
            # Integrate each response branch independently. Do not use charge().
            result = np.zeros(paid.shape)
            for branch, weight in enumerate((1 - p, p)):
                start = first[..., branch]
                rest = later[..., branch]
                x = future * c2[0, start] + (1 - future) * c2[1, start]
                y = future * c3[0, rest] + (1 - future) * c3[1, rest]
                n = v["horizons"][:, None, None]
                result += weight * np.where(paid, (0.02 + x + (n - 1) * y) / n, y)
            np.testing.assert_allclose(
                result, v["loss"][..., v["order"]], rtol=0, atol=1e-12
            )
            np.testing.assert_allclose(
                v["meanLoss"], result.mean(-1), atol=1e-12, rtol=0
            )
            self.assertTrue((v["perPairTwo"][..., 1] <= 2).all())
            expected = result[..., [0, 1, 3], :] - result[..., 2:3, :]
            np.testing.assert_allclose(v["gain"], expected.mean(-1), atol=1e-12, rtol=0)
            np.testing.assert_array_equal(
                v["passed"], (expected.mean(-1)[:, 0, 0, 2, :2] >= 0.0001).all(-1)
            )

    def test_two_probe_scores(self):
        with (
            np.load(trial.DEST.with_suffix(".npz")) as v,
            np.load(trial.shared.DEST.with_suffix(".npz")) as plan,
            np.load(trial.plan.conflict.score.DEST.with_suffix(".npz")) as native,
        ):
            truth = native["truth"]
            costs = ((plan["forecast"][..., None] - truth[None, None]) ** 2).mean(
                (-1, -2)
            )
            costs += 0.02 * (plan["queries"] >= 0).sum(-1)
            np.testing.assert_allclose(
                costs, v["perPairTwo"][..., 0], atol=1e-12, rtol=0
            )
