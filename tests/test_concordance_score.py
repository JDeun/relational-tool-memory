"""Disjoint calibration, complementary controls and correction accounting."""

import unittest

import numpy as np
import rtm_concordance_score as score
from test_concordance_policy import fixtures

plan = score.plan


def synthetic(seed):
    rng = np.random.default_rng(seed)
    trace = rng.normal(size=(224, 2, 7))
    trace[:, 1, 3] = -trace[:, 0, 3]
    logits = rng.normal(size=(3, 224, 2))
    return {"roleTrace": trace, "logits": logits, "sensitivity": np.array(0.2)}


class ConcordanceScore(unittest.TestCase):
    def test_changing_unseen_has_no_training_effect(self):
        x = synthetic(13)
        a = plan.prepare(x)
        held = plan.data.order() >= 128
        x["logits"][:, held] *= -3.0
        x["roleTrace"][held] *= -2.0
        b = plan.prepare(x)
        for k in ("externalBeta", "externalRatio", "externalLoss", "scale", "dev"):
            np.testing.assert_array_equal(a[k], b[k])
        self.assertFalse(np.array_equal(a["score"], b["score"]))
        for k in (1, 2, 4, 5, 6):
            np.testing.assert_allclose(
                a["prob"][k, 0], 1 - a["prob"][k, 1], atol=1e-14, rtol=0
            )

    def test_two_direction_calibration_and_reversal(self):
        scores = np.random.default_rng(1).normal(size=(7, 2, 112))
        z = plan.calibrate(scores)
        mirror = plan.calibrate(-scores[:, ::-1])
        np.testing.assert_allclose(z["dev"], mirror["dev"], rtol=0, atol=1e-15)
        np.testing.assert_array_equal(z["scale"], mirror["scale"])
        np.testing.assert_allclose(
            z["prob"], 1 - mirror["prob"][:, ::-1], rtol=0, atol=1e-15
        )

    def test_zero_request_and_budget(self):
        rows = [plan.prepare(synthetic(i)) for i in range(2)]
        v = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
        policy, obs, events = fixtures(v["prob"])
        v.update(policy)
        v["alignment"][0] = 0
        r = score.aggregate(v, obs, events)
        self.assertEqual(r["pooledAgreement"][0], 0)
        np.testing.assert_array_equal(r["rawGain"][:, 1], 0)
        np.testing.assert_array_equal(r["rawLoss"][:, 1], 0)
        np.testing.assert_allclose(r["cost"][:, 5, 0], 0.25)
        np.testing.assert_array_equal(
            r["rawCount"] - r["rawCount"][:, 1:2], r["rawGain"] - r["rawLoss"]
        )
        np.testing.assert_allclose(
            r["cost"][:, :, 2] - r["cost"][:, :, 3],
            0.04 * r["count"][:, :, 2] / 48,
            atol=1e-12,
        )
