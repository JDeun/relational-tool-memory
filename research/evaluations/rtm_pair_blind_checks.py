"""R886. Check held-out scoring and actions without querying any tool."""

import copy
import unittest
from unittest.mock import patch

import numpy as np
import rtm_pair_blind_score as score

trial = score.trial


class Blind(unittest.TestCase):
    def test_group_comparison(self):
        truth = np.tile([False, True], 64)
        y = np.broadcast_to(truth[:, None], (128, 8)).astype(float)
        obs = {
            "use": np.ones_like(y),
            "drop": np.zeros_like(y),
            "truth": truth,
            "prior": np.full_like(y, 0.5),
            "checked": y,
        }
        r = score.receipts(obs, y, np.ones(128, bool))
        self.assertTrue(r["pass"])
        for detail in r["groups"].values():
            self.assertEqual(detail["gain"], 0.25)
            self.assertEqual(detail["bounds"], [0.25, 0.25])
        self.assertFalse(score.receipts(obs, 1 - y, np.ones(128, bool))["pass"])

    def test_policy_no_later_information(self):
        rng = np.random.default_rng(88601)
        x = rng.dirichlet(np.ones(8), size=(4, 32, 8, 2)).reshape(4, 32, 8, 16) * 0.5
        sets = [{"x": r.tolist()} for r in x]
        base = 2 * x[..., 9::2].sum(-1).ravel()
        prior = 2 * x[..., 1:8:2].sum(-1).ravel()
        direct = {"base": base, "prior": prior, "linear": base, "bilinear": base}
        models = {}
        for m in trial.inputs.MODELS:
            offset = rng.uniform(-0.1, 0.1, 1024)
            predictions = {
                "base": base,
                "prior": prior,
                "internal": 0.5 + offset,
                "frozen": np.full(1024, 0.5),
                "anchored": (base + offset).clip(0, 1),
                "removed": base,
            }
            models[m] = {"model": m, "predictions": predictions}
        before = trial.policy(sets, direct, models)
        for row in sets:
            for group in row["x"]:
                group[1:] = group[:0:-1]
        for proof in models.values():
            p = proof["predictions"]
            for k in ("internal", "anchored"):
                p[k] = np.where(np.arange(1024) % 8 == 0, p[k], 0.5 if k == "internal" else base)
        self.assertEqual(before, trial.policy(sets, direct, models))
        for weights in before.values():
            np.testing.assert_allclose(np.array(weights).reshape(16, 8).sum(-1), 2, atol=1e-12, rtol=0)
        broken = copy.deepcopy(models)
        broken[trial.inputs.MODELS[0]]["predictions"]["anchored"][0] = 0.123
        with self.assertRaises(AssertionError):
            trial.policy(sets, direct, broken)

    def test_wrong_commitment_prevents_execution(self):
        with (
            patch.object(trial, "published", return_value=({}, "valid")),
            patch.object(trial.b.decoder.excursion, "outcomes") as call,
        ):
            with self.assertRaises(AssertionError):
                trial.execute(886, "other")
            call.assert_not_called()
