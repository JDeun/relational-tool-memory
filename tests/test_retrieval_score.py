"""Preregistered criteria for unseen retrieval versus an internal improvement."""

import unittest

import numpy as np
import rtm_retrieval_score as score


class Readout(unittest.TestCase):
    def test_retrieval_requires_more_than_one_favorable_tool(self):
        y = np.tile([1, 1, 0, 0], 12)
        s = np.ones((2, 2, 112))
        s[0, 1, 64:] = 2 * y - 1
        s[1, 0, 64:68] = 1 - 2 * y[:4]
        s[1, 1, 64:68] = 2 * y[:4] - 1
        x = score.compare(s, y)
        np.testing.assert_array_equal(x["retrievalCount"], [[24, 48], [22, 26]])
        np.testing.assert_array_equal(x["retrievalPass"], [True, False])

    def test_two_screens_and_observation_boundary(self):
        y = np.tile([1, 1, 0, 0], 12)
        truth = np.array([[y, 1 - y], [1 - y, y]], np.uint8)
        prob = np.full((2, 5, 2, 48), 0.5)
        prob[:, 0, 0] = np.where(y, 0.95, 0.05)
        prob[:, 0, 1] = 1 - prob[:, 0, 0]
        prob[1, 3] = prob[1, 0]
        m = score.frozen.primary.inspect.plan(prob)["mask"]
        common = np.broadcast_to(np.arange(48) < 12, m.shape)
        mask = np.stack([m, common], axis=1)
        reply = np.where(mask.reshape(-1, 2, 1, 48), np.arange(2)[:, None], 2).astype(
            np.uint8
        )
        events = {"reply": reply, "truth": truth}
        data = {
            "mask": mask,
            "prob": prob,
            "retrieval": np.ones((2, 2, 112)),
            "score": np.ones((2, 5, 112)),
        }
        result = score.aggregate(data, events)
        np.testing.assert_array_equal(result["internalPass"], [True, False])
        np.testing.assert_array_equal(result["decisions"], False)
        reply[reply == 2] = 0
        with self.assertRaises(ValueError):
            score.aggregate(data, events)

    def test_external_uses_development_only(self):
        rng = np.random.default_rng(5890)
        gap = rng.normal(size=(3, 224, 2))
        v = {
            "logits": gap,
            "margins": rng.uniform(-0.8, 0.8, (224, 4)),
            "counts": np.tile([3, 0], (224, 1)),
            "lengths": np.full(224, 4),
        }
        v["margins"][:, 3] = 0
        v["margins"] = v["margins"].ravel()
        s = rng.normal(size=112)
        ref = score.frozen.estimate(v, s)
        s[64:] += 10
        gap[:, score.frozen.data.prior.old.orders()[1] >= 128, 0] += rng.normal(size=96)
        altered = score.frozen.estimate(v, s)
        for k in ("scale", "beta", "ratio", "externalDev"):
            np.testing.assert_array_equal(ref[k], altered[k])
