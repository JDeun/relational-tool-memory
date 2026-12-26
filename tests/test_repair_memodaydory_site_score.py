"""Synthetic site ranking, grouped holdout and profile checks without disk data."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_site_score as check
from rtm_repair_memodaydory_site_fit import fit, predict


def _fixture():
    rng = np.random.default_rng(77401)
    layout = rng.permutation(32).reshape(8, 4)
    y = rng.random((8, 8)) < 0.5
    # Store synthetic arrays in physical order, excluding no shuffled pair.
    forward = (layout.ravel()[:, None] * 2 + np.arange(2)).reshape(8, 8)
    shuffled = y.ravel()[forward]
    state = rng.normal(size=(8, 8, 3)).astype(np.float32)
    x = state.reshape(64, 3)[forward]
    states = np.repeat(np.concatenate([x, x[:1]])[:, None], 52, axis=1)
    margin = np.concatenate([shuffled, shuffled[:1]]).astype(np.float32)
    baseline = np.full(9, 100, dtype=np.int64)
    baseline[2] = 300
    peak = np.full((9, 53), 300, dtype=np.int64)
    peak[2, 16:] = 350
    peak[5, 12:] = 330
    # A slow high-peak repeat must not count towards either cost or scores.
    peak[-1] = 9000
    ns = np.tile(np.arange(1, 54, dtype=np.int64), (9, 1))
    ns[-1] *= 1000
    raw = {
        "states": states,
        "margin": margin,
        "profile_margin": margin.copy(),
        "baseline": baseline,
        "peak": peak,
        "ns": ns,
        "lengths": np.full((9, 8), 51, np.int64),
        "briefLengths": np.full((9, 8), 38, np.int64),
    }
    return raw, shuffled, layout, state, y


class SiteScoreTest(unittest.TestCase):
    def test_whole_scenario_holdouts_against_manual_folds(self):
        raw, shuffled, layout, x, y = _fixture()
        result = check.score(raw, shuffled, layout, width=3)
        self.assertEqual(result["base"], {"correct": 64, "byScenario": [8] * 8})
        self.assertEqual(len(result["sites"]), 52)
        np.testing.assert_array_equal(shuffled.ravel()[result["scenarioRows"]], y)
        self.assertEqual(result["tokens"], 64 * 38)
        self.assertEqual(result["paddedTokens"], 64 * 38)
        individual, relation = [], []
        for i in range(8):
            keep = np.arange(8) != i
            a, r = predict(x[[i]], *fit(x[keep], y[keep]))
            individual.append(int(((a[0] > 0) == y[i]).sum()))
            relation.append(int(((r[0] > 0) == (y[i, ::2] == y[i, 1::2])).sum()))
        for j, row in enumerate(result["sites"]):
            self.assertEqual(row["layer"], j)
            self.assertEqual(row["answer"]["byScenario"], individual)
            self.assertEqual(row["relation"]["byScenario"], relation)
        json.dumps(result, allow_nan=False)

    def test_peak_maxima_and_times_in_physical_order_without_repeat(self):
        raw, _, layout, _, _ = _fixture()
        raw["states"].fill(0)
        yes = np.zeros((8, 8), np.bool_)
        yes[:, ::2] = True
        result = check.score(raw, yes, layout, width=3)
        self.assertEqual(
            result["full"], {"ns": 424, "peakBytes": 350, "extraBytes": 230}
        )
        bounds = [s["savingUpperBound"] for s in result["sites"]]
        self.assertEqual(bounds[0], {"ns": 416, "peakBytes": 50, "extraBytes": 30})
        self.assertEqual(bounds[12], {"ns": 320, "peakBytes": 20, "extraBytes": 0})
        self.assertEqual(bounds[16], {"ns": 288, "peakBytes": 0, "extraBytes": 0})
        self.assertTrue(result["passed"])
        self.assertEqual(result["rankedCandidates"], list(range(12)))
        self.assertEqual(result["sites"][0]["answer"]["correct"], 32)
        self.assertEqual(result["sites"][0]["relation"]["correct"], 32)
        yes.fill(False)
        self.assertFalse(check.score(raw, yes, layout, width=3)["passed"])

    def test_thresholds_and_tie_breaks(self):
        rows = [
            {
                "layer": j,
                "relation": {"correct": r},
                "answer": {"correct": a},
                "savingUpperBound": {"peakBytes": p, "extraBytes": e},
            }
            for j, r, a, p, e in [
                (0, 23, 64, 1, 1),
                (1, 24, 45, 1, 1),
                (3, 24, 45, 1, 1),
                (42, 32, 64, 1, 1),
                (5, 32, 64, 0, 1),
                (6, 32, 64, 1, 0),
                (7, 24, 46, 1, 1),
                (41, 25, 0, 1, 1),
            ]
        ]
        self.assertEqual(check._rank(rows[::-1]), [41, 7, 1, 3])

    def test_signed_zero_replay_and_capture_drift_rejected(self):
        for key in ("states", "profile_margin", "margin"):
            raw = _fixture()[0]
            for k in ("states", "profile_margin", "margin"):
                raw[k].fill(0)
            raw[key][-1].fill(-0.0)
            with self.assertRaisesRegex(ValueError, "parity"):
                check.validate(raw, 3)

    def test_malformed_measurements_and_layout_rejected(self):
        for key, index, bad in (
            ("ns", (0, 1), 1),
            ("peak", (3, 2), 299),
            ("baseline", 0, 301),
            ("baseline", 1, 0),
            ("states", (3, 2, 1, 0), np.nan),
            ("margin", (0, 1), np.inf),
            ("lengths", (1, 2), 0),
            ("briefLengths", (3, 1), 52),
            ("lengths", (8, 0), 50),
        ):
            raw = _fixture()[0]
            raw[key][index] = bad
            with self.assertRaises(ValueError):
                check.validate(raw, 3)
        raw, yes, layout, _, _ = _fixture()
        layout[0, 1] = layout[0, 0]
        with self.assertRaises(ValueError):
            check.score(raw, yes, layout, width=3)
        with self.assertRaises(ValueError):
            check.validate(raw)
        raw["ns"] = raw["ns"].astype(float)
        with self.assertRaises(ValueError):
            check.validate(raw, 3)

    def test_reject_manifest_mismatch_before_loading_arrays(self):
        info = json.dumps({"panel": "A", "torch": "synthetic", "raw": "raw"})
        for digests, expected in (
            (["wrong"], "A"),
            (["seal", "wrong"], "A"),
            (["seal"], "B"),
        ):
            with (
                patch.object(check.io, "sha", side_effect=digests),
                patch.object(Path, "read_text", return_value=info),
                patch.object(np, "load") as load,
                self.assertRaises(ValueError),
            ):
                check._load(Path("."), "seal", {"panel": expected})
            load.assert_not_called()
