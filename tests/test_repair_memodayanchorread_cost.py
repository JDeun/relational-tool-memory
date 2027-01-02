"""Only synthetic traces for the descriptive R8929–30 cost breakdown."""

import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayanchorread_cost as cost

eq = np.testing.assert_array_equal


def panel():
    schedule = np.random.default_rng(892706)
    shape = (7, 64, 4)
    state = np.zeros(shape, dtype=np.int64)
    state[[0, 3, 4, 5]] = 2048
    return {
        "order": np.stack([schedule.permutation(7) for _ in range(8)]),
        "wallMs": np.ones(shape),
        "tokens": np.full(shape, 10),
        "stateBytes": state,
        "mJ": np.tile([100, 1100], (7, 8, 1)),
    }


class CostTest(unittest.TestCase):
    def setUp(self):
        self.raw = panel()

    def test_first_and_seven_later_requests(self):
        self.raw["wallMs"][3, :32, 0] = 9
        self.raw["wallMs"][3, 32:, 0] = 8
        result = cost.summarize(self.raw)
        self.assertEqual(
            set(result), {"linear", "late", "residual", "skip", "external"}
        )
        conditional = result["residual"]
        self.assertEqual(conditional["firstMeanMs"], 9)
        self.assertEqual(conditional["laterMeanMs"], 2)
        self.assertEqual(conditional["wallMs"], 32 * 23)
        self.assertEqual(conditional["totalPaddedTokens"], 2560)
        self.assertEqual(conditional["stateBytesMaxPerPair"], 2048)
        self.assertEqual(conditional["stateBytesSumOverPairs"], 32 * 2048)
        self.assertEqual(result["linear"]["stateBytesSumOverPairs"], 0)
        eq(conditional["wallComparison"]["ratioCI95Pct"], [100, 100])
        self.assertEqual(conditional["wallComparison"]["conditionalHigherBlocks"], 0)

    def test_same_blocks_and_paired_ratios(self):
        # Only second-task timings vary. A naive task-major reshape would
        # concentrate all eight changes into the second half of the blocks.
        for b in range(8):
            self.raw["wallMs"][3, 32 + 4 * b, 0] += b
            self.raw["wallMs"][1, 4 * b, 0] += 7 - b
        self.raw["mJ"][3, :, 1] += 100 * np.arange(8)
        self.raw["mJ"][1, :, 1] += 100 * np.arange(8)[::-1]
        result = cost.summarize(self.raw)
        eq(result["residual"]["wallMsByBlock"], np.arange(32, 40))
        eq(result["linear"]["wallMsByBlock"], np.arange(39, 31, -1))
        self.assertAlmostEqual(result["residual"]["energyJ"], 10.8)
        draws = np.random.default_rng(893211).integers(8, size=(4096, 8))
        for metric, offset in (("wallComparison", 32), ("energyComparison", 10)):
            details = result["linear"][metric]
            self.assertEqual(details["validBlocks"], 8)
            self.assertEqual(details["conditionalHigherBlocks"], 4)
            self.assertEqual(details["ratioPct"], 100)
            numerator = 8 * offset + draws.sum(axis=1)
            denominator = 8 * (offset + 7) - draws.sum(axis=1)
            eq(
                details["ratioCI95Pct"],
                np.quantile(100 * numerator / denominator, [0.025, 0.975]),
            )

    def test_counter_gaps_preclude_full_run_ratios(self):
        self.raw["mJ"][3, :, 1] += 100
        self.raw["mJ"][1, :3] = [[-1, 1], [5, 5], [8, 2]]
        paths = cost.summarize(self.raw)
        self.assertIsNone(paths["linear"]["energyJ"])
        self.assertEqual(paths["linear"]["energyJByBlock"][:3], [None] * 3)
        details = paths["linear"]["energyComparison"]
        self.assertEqual(details["conditionalHigherBlocks"], 5)
        self.assertEqual(details["validBlocks"], 5)
        self.assertIsNone(details["ratioPct"])
        self.assertIsNone(details["ratioCI95Pct"])
        self.assertEqual(paths["late"]["energyComparison"]["ratioPct"], 110)
        self.raw["mJ"][3, 7] = [-1, -1]
        paths = cost.summarize(self.raw)
        self.assertIsNone(paths["late"]["energyComparison"]["ratioPct"])
        self.assertEqual(paths["late"]["wallComparison"]["ratioPct"], 100)

    def test_bad_order_or_trace(self):
        for key, index, value in (
            ("order", 0, self.raw["order"][0, ::-1]),
            ("wallMs", (2, 4, 1), np.nan),
            ("stateBytes", (3, 63, 0), 1),
            ("tokens", (1, 63, 0), 0),
        ):
            with self.subTest(key=key):
                raw = panel()
                raw[key][index] = value
                with self.assertRaises(ValueError):
                    cost.summarize(raw)

    def test_main_prints_without_saving(self):
        stdout = io.StringIO()
        with (
            patch.object(cost.data, "read", side_effect=[self.raw, panel()]) as read,
            patch.object(cost.data.io, "save") as save,
            redirect_stdout(stdout),
        ):
            cost.main()
        self.assertEqual([c.args for c in read.call_args_list], [(8929,), (8930,)])
        save.assert_not_called()
        report = json.loads(stdout.getvalue())
        self.assertIn("post hoc", report["analysis"])
        self.assertEqual(report["seed"], 893211)
        self.assertEqual(set(report["models"]), {"qwen", "gemma"})
