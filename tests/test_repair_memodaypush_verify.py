"""Synthetic replay of room assignments and the separately timed responses."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaypush_policy as policy
import rtm_repair_memodaypush_score as score
import rtm_repair_memodaypush_verify as verify

eq = np.testing.assert_array_equal


def _panel():
    p = np.arange(64)
    choice = p % 2
    future = np.tile([6, 1], (64, 4, 1))
    assigned = future[p, :, choice]
    opposite = future[p, :, 1 - choice]
    logits = np.zeros((64, 9, 4, 8))
    # Both raw copy branches prefer room 6. Their contrast is informative.
    logits[:, 1, :, 6] = 2
    logits[:, 2, :, 6] = 1
    logits[:, (3, 5), :, 6] = 1
    logits[:, (4, 6), :, 1] = 1
    logits[:, 7] = np.eye(8)[opposite]
    logits[:, 8] = np.eye(8)[assigned]
    timed = np.zeros((4, 64, 4, 2, 8))
    timed[1, :, :, 0] = logits[p, 1 + choice]
    timed[2, :, :, 0] = logits[p, 5 + choice]
    timed[3] = logits[:, 1:3].transpose(0, 2, 1, 3)
    arithmetic = (5 * (p % 8) + p // 8) % 8
    units = np.repeat([0, 1, 1, 2], 64).reshape(4, 64)
    energy = np.tile([100, 1100], (4, 8, 1))
    energy[0] = -1
    raw = {
        "scores": logits,
        "mathScores": np.repeat(np.eye(8)[arithmetic, None], 9, axis=1),
        "arithmetic": arithmetic,
        "timedScores": timed,
        "timedPred": np.stack(
            (assigned, np.full_like(assigned, 6), assigned, assigned)
        ),
        "wallMs": 0.1 + 2 * units,
        "cpuMs": 0.05 + units,
        "peakExtra": 8192 * units,
        "tokens": 192 * units,
        "cacheBytes": 4096 * units,
        "forwards": 2 * np.minimum(units, 1),
        "mJ": energy,
    }
    return raw, future, choice, assigned


def _lock(raw, future):
    return policy.freeze(raw["scores"], raw["mathScores"], np.sort(future, axis=-1))


class PushVerifyTest(unittest.TestCase):
    def setUp(self):
        self.raw, self.future, self.choice, self.target = _panel()

    def audit(self):
        return verify.audit(
            self.raw,
            self.future,
            self.choice,
            self.target,
            _lock(self.raw, self.future),
        )

    def test_replays_diagnostic_separately_from_timing(self):
        self.raw["timedScores"][2, 0, 0, 0] = 0
        self.raw["timedPred"][2, 0, 0] = 1
        result = self.audit()
        eq(result["joint"], [0, 0, 256, 256, 256])
        eq(result["hits"], [128, 128, 256, 256, 256, 256])
        eq(result["timedHits"], [256, 128, 255, 256])
        eq(result["drift"], [0, 0, 1, 0])
        eq(result["energyJ"], [-1, 8, 8, 8])
        self.assertTrue(result["passed"])
        self.assertTrue(result["costPass"])
        self.assertFalse(result["directWin"])

    def test_recovery_and_arithmetic_criteria(self):
        self.raw["mathScores"][0, 5] = np.eye(8)[7]
        self.assertTrue(self.audit()["passed"])
        self.raw["mathScores"][1, 6] = np.eye(8)[7]
        result = self.audit()
        self.assertFalse(result["passed"])
        self.assertTrue(result["improved"])
        self.raw["scores"][0, 8] = 0
        self.assertFalse(self.audit()["improved"])

    def test_equal_totals_do_not_hide_a_per_policy_cost_mismatch(self):
        self.raw["tokens"][2, :2] += [1, -1]
        self.raw["mJ"][3, 4] = [100, 100]
        result = self.audit()
        self.assertFalse(result["costPass"])
        self.assertEqual(result["energyJ"][3], -1)
        self.assertEqual(result["joulesPerCorrect"][3], -1)

    def test_changed_timed_answer_rejected(self):
        self.raw["timedPred"][3, 3, 2] = 6
        with self.assertRaisesRegex(AssertionError, "timedPred"):
            self.audit()

    def test_report_replays_scoring_and_detects_changed_peak(self):
        rng = np.random.default_rng(881302)
        calls = np.concatenate([rng.permutation(8)[:3] + j * 8 for j in range(8)])
        probe = np.full((64, 3), -1)
        probe[calls, :2] = [5, 7]
        probe[calls, 2] = 5 + 2 * self.choice[calls]
        history = np.tile([2, 3, 2], (64, 2, 1))
        history[..., 2] += self.choice[:, None]
        public = {
            "future": self.future,
            "histories": history,
            "choice": self.choice,
            "changed": np.zeros(64, dtype=int),
            "calls": np.isin(np.arange(64), calls),
            "probe": probe,
        }
        order = np.stack(
            [np.random.default_rng(881303 + i).permutation(4) for i in range(8)]
        )
        ep = {"choice": self.choice, "order": order}
        truth = {"source": self.choice, "target": self.target}
        lock = {k: np.stack([v, v]) for k, v in _lock(self.raw, self.future).items()}
        lock["source"] = self.choice
        result = score.summarize(self.future, [self.raw, self.raw], lock, truth)
        panels = dict(enumerate([public, ep, self.raw, self.raw, lock, result], 8813))
        with (
            patch.object(verify.data, "read", side_effect=panels.__getitem__),
            patch.object(verify.data, "PINS", {k: str(k) for k in panels}),
            patch.object(verify.data, "labels", return_value=truth),
        ):
            meta, checked = verify.report()
            self.assertEqual(meta["run"], 8819)
            eq(checked["reproduced"], True)
            result["peak"][1, 2] += 1
            with self.assertRaisesRegex(AssertionError, "peak"):
                verify.report()
