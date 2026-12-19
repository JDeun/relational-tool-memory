"""Synthetic tests of the independent response trial. No real outcomes."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_carry_delivery_transfer as reference
import rtm_carry_online_current_trust_trial as trial


class TrustTrial(unittest.TestCase):
    def test_rules(self):
        ok = {"mean": 1.0, "n": 1, "bounds": [0.05, 1.0]}
        peers = {"peer": dict.fromkeys(trial.TARGETS, ok)}
        good = {"change": ok}
        self.assertTrue(trial.pass_all(peers, good, ok, 0.01))
        self.assertFalse(trial.pass_all(peers, good, ok, 0.0099))
        self.assertFalse(trial.pass_all(peers, good, dict(ok, bounds=[0.0, 1.0]), 0.1))
        self.assertIsNone(trial.pass_all(peers, {"change": {"mean": None}}, ok, 0.1))
        self.assertIsNone(trial.pass_all(peers, good, dict(ok, n=0), 0.1))
        self.assertEqual(trial.ablation("paired_internal"), ("limited", 0.01))
        self.assertEqual(trial.ablation("cal_internal"), ("conditional", 0.05))

    def test_contrast(self):
        rng = np.random.default_rng(2459)
        sample = trial.draws(246501)
        d = rng.normal(size=(128, 64))
        for m in (d > 0, d > 100, d > 3.2):
            self.assertEqual(
                trial.contrast(sample, m)(d), reference.effect(d, m, sample)
            )

    def test_schedule_and_delay(self):
        n = 128
        steps = np.tile(np.arange(0, 64, 8), (n, 1))
        base = np.zeros((n, 9, 64))
        branches = np.ones((n, 9, 8, 64))
        flips = np.tile(np.arange(9), (n, 1))
        stop = np.full((n, 9), 3)
        j = np.zeros((n, 9, 4), int)
        assert len(trial.NAMES) == 27
        weights = np.full((len(trial.NAMES), n, 9, 4), 0.5)
        weights[trial.NAMES.index("none")] = 0.0
        weights[trial.NAMES.index("full")] = 1.0
        j, a, p, _ = trial.frozen.forecast(
            base, branches, steps, flips, j, stop, weights
        )
        np.testing.assert_array_equal(p[..., :26], 0.0)
        np.testing.assert_array_equal(p[..., 26], a)
        np.testing.assert_array_equal(j, 0)
        doc = {
            k: np.stack([v, v])
            for k, v in {"forecast": p, "alpha": a, "stop": stop, "wrong": j}.items()
        }
        phase = np.tile(np.arange(64) % 5, (n, 1))
        mask = np.ones(n, bool)
        with patch.object(trial.seal, "DRAWS", 32):
            r = trial.evaluate(
                doc, slice(None), np.ones((n, 64)), phase, mask, mask, 246502
            )
        decision = trial.decide({"usual": r, "shifted": r})
        self.assertFalse(decision["calibration"])
        self.assertFalse(decision["gemma"])
        self.assertFalse(any(decision["specific"]["alarm"].values()))
        self.assertEqual(r["alarm"]["brier"]["full"], 26 / 64)
        self.assertEqual(r["alarm"]["brier"]["none"], 1.0)

    def test_joint_requirement(self):
        v = {"n": 1, "bounds": [0.001, 0.1]}
        rows = {
            k: {
                "specific": True,
                "gains": {"gemma-e2b-fast": {"all": v}, "internal": {"all": v}},
            }
            for k in trial.frozen.CANDIDATES
        }
        r = {k: {"candidates": rows} for k in trial.frozen.SCHEDULES}
        self.assertTrue(trial.decide({"usual": r, "shifted": r})["calibration"])
        v["bounds"][0] = 0.0
        self.assertFalse(trial.decide({"usual": r, "shifted": r})["gemma"])
        v["n"] = 0
        self.assertIsNone(trial.decide({"usual": r, "shifted": r})["calibration"])


if __name__ == "__main__":
    unittest.main()
