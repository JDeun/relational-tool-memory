"""Synthetic checks of report filtering, routing ties and frozen thresholds."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayvalve_policy as lock


def panel(seed=301):
    rng = np.random.default_rng(seed)
    return {
        "scores": rng.normal(size=(64, 3, 7, 4, 2, 2)).astype(np.float32),
        "directScores": rng.normal(size=(64, 2, 4, 2, 2)).astype(np.float32),
        "mathScores": rng.normal(size=(64, 7, 8)).astype(np.float32),
        "cosine": rng.uniform(-1, 1, size=(64, 7, 2)).astype(np.float32),
    }


def margin(x):
    (a, b), (c, d) = x.tolist()
    return (a - b) - (c - d)


class ValvePolicyTest(unittest.TestCase):
    def test_all_arms_and_rebuild_from_gate_only(self):
        median = np.arange(64, dtype=np.float64).reshape(2, 2, 2, 8) / 8 - 4
        records = {8895: {"median": median}, 8896: panel(), 8897: panel(437)}
        pins = {n: str(n) for n in records}
        with (
            patch.object(lock.data, "PINS", pins),
            patch.object(lock.data, "read", side_effect=records.__getitem__),
            patch.object(
                lock.data, "labels", side_effect=AssertionError("Outcome leak")
            ),
        ):
            meta, out = lock.report()
        self.assertEqual(meta["run"], 8898)
        self.assertEqual(meta["sources"], list(pins.values()))
        self.assertEqual(
            set(out), {"margins", "pred", "arithmetic", "route", "rebuild"}
        )
        self.assertEqual(out["margins"].shape, (2, 64, 10, 2, 4))
        self.assertEqual(out["margins"].dtype, np.float64)
        self.assertEqual(out["rebuild"].shape, (2, 64, 2, 4))
        for key in ("route", "arithmetic"):
            self.assertEqual(out[key].shape, (2, 64, 7))
        for model in range(2):
            raw = records[8896 + model]
            np.testing.assert_array_equal(
                out["arithmetic"][model], raw["mathScores"].argmax(-1)
            )
            np.testing.assert_array_equal(out["route"][model], raw["cosine"].argmax(-1))
            for p, j, b in np.ndindex(64, 4, 2):
                threshold = median[model, p // 32, p % 2]
                expected = [margin(raw["directScores"][p, b, j])]
                for mode in range(3):
                    expected.extend(
                        margin(raw["scores"][p, mode, branch, j])
                        for branch in (0, 1 + b, 3 + b)
                    )
                np.testing.assert_array_equal(
                    out["margins"][model, p, :, b, j], expected
                )
                limits = [threshold[0]] + list(threshold[1:4]) * 3
                np.testing.assert_array_equal(
                    out["pred"][model, p, :, b, j], np.greater(expected, limits)
                )
                damaged_or_restored = (
                    margin(raw["scores"][p, 1, 5 + b, j]) > threshold[2]
                )
                self.assertEqual(out["rebuild"][model, p, b, j], damaged_or_restored)

    def test_cosine_is_diagnostic_only_and_ties_choose_a(self):
        raw = panel()
        median = np.zeros((2, 2, 8))
        raw["cosine"].fill(0.25)
        a = lock.policy(*raw.values(), median)
        raw["cosine"][..., 1] = 0.5
        b = lock.policy(*raw.values(), median)
        np.testing.assert_array_equal(a["route"], 0)
        np.testing.assert_array_equal(b["route"], 1)
        for k in ("pred", "margins", "arithmetic", "rebuild"):
            np.testing.assert_array_equal(a[k], b[k])

    def test_float64_before_subtraction_and_strict_comparison(self):
        raw = panel()
        raw["scores"][:] = [[2**25, 0], [2**25, 1]]
        raw["directScores"][:] = [[2**25, 0], [2**25, 1]]
        median = np.ones((2, 2, 8))
        result = lock.policy(*raw.values(), median)
        np.testing.assert_array_equal(result["margins"], 1.0)
        np.testing.assert_array_equal(result["pred"], 0)
        np.testing.assert_array_equal(result["rebuild"], 0)
        median[..., 2] = np.nextafter(1.0, 0.0)
        result = lock.policy(*raw.values(), median)
        np.testing.assert_array_equal(result["pred"][:, [2, 5, 8]], 1)
        self.assertEqual(result["pred"].sum(), 64 * 3 * 2 * 4)
        np.testing.assert_array_equal(result["rebuild"], 1)

    def test_incomplete_modes_and_nonfinite_diagnostics(self):
        median = np.zeros((2, 2, 8))
        for key in panel():
            raw = panel()
            raw[key].flat[0] = np.inf
            with self.assertRaises(ValueError):
                lock.policy(*raw.values(), median)
        raw = panel()
        raw["scores"] = raw["scores"][:, :2]
        with self.assertRaises(ValueError):
            lock.policy(*raw.values(), median)
