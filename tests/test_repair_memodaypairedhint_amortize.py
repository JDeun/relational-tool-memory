"""Exact amortization checks on synthetic paired reference measurements."""

import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaypairedhint_amortize as costs


def panel():
    ms = np.full((7, 64, 4), 2.0)
    ms[3] = 1
    energy = np.tile([100, 2100], (7, 8, 1))
    energy[3, :, 1] = 1100
    return {
        "wallMs": ms,
        "mJ": energy,
        "setupMs": np.full(64, 12.0),
        "setupMJ": np.array([500, 24500]),
    }


class AmortizeTest(unittest.TestCase):
    def setUp(self):
        self.raw = panel()
        self.hits = np.full(7, 128)

    def compare(self, name):
        return costs.summarize(self.raw, self.hits)["comparisons"][name]

    def test_setup_once_strict_time_and_nonstrict_energy(self):
        report = costs.summarize(self.raw, self.hits)
        self.assertEqual(report["setupMs"], 768)
        self.assertEqual(report["setupJ"], 24)
        for name in ("plain", "early"):
            x = report["comparisons"][name]
            self.assertEqual(x["timeFromBatch"], 4)
            self.assertEqual(x["energyFromBatch"], 3)
            self.assertEqual(x["firstSustainedBatch"], 4)
            for key in ("timePerCorrectRatio", "joulesPerCorrectRatio"):
                self.assertEqual(x[key], {"one": 2, "ten": 0.65, "steadyState": 0.5})
        for name in ("late", "prototype"):
            x = report["comparisons"][name]
            self.assertEqual(x["firstSustainedBatch"], 1)
            for key in ("timePerCorrectRatio", "joulesPerCorrectRatio"):
                self.assertEqual(x[key]["one"], 0.8)
                self.assertEqual(x[key]["ten"], 13 / 23)

    def test_single_clock_tick_and_meter_increment(self):
        self.raw["setupMs"][0] -= 0.000001
        self.assertEqual(self.compare("plain")["firstSustainedBatch"], 3)
        self.raw["setupMJ"][1] += 1
        self.assertEqual(self.compare("plain")["firstSustainedBatch"], 4)
        self.raw["mJ"][0] = self.raw["mJ"][3]
        self.assertIsNone(self.compare("plain")["firstSustainedBatch"])

    def test_shared_setup_weighted_by_hits_and_temporary_savings(self):
        self.hits[1] = 64
        self.raw["wallMs"][1] = 0.375
        x = self.compare("late")
        self.assertLess(x["timePerCorrectRatio"]["one"], 1)
        self.assertGreater(x["timePerCorrectRatio"]["steadyState"], 1)
        self.assertIsNone(x["firstSustainedBatch"])
        self.raw["wallMs"][1] = 0.5
        x = self.compare("late")
        self.assertEqual(x["timePerCorrectRatio"]["steadyState"], 1)
        self.assertEqual(x["timeFromBatch"], 1)
        self.assertEqual(x["firstSustainedBatch"], 1)

    def test_equal_unit_cost_and_equal_setup(self):
        self.raw["mJ"][2] = self.raw["mJ"][3]
        self.assertEqual(self.compare("prototype")["energyFromBatch"], 1)
        self.raw["wallMs"][2] = self.raw["wallMs"][3]
        self.assertIsNone(self.compare("prototype")["timeFromBatch"])

    def test_integer_threshold_above_float_precision(self):
        self.raw["mJ"][0] = self.raw["mJ"][3]
        self.raw["mJ"][0, 0, 1] += 1
        self.raw["setupMJ"] = np.array([0, 2**60 + 1])
        self.assertEqual(self.compare("plain")["firstSustainedBatch"], 2**60 + 1)

    def test_invalid_measurements_are_not_never(self):
        for key, index, value in (
            ("setupMs", 0, 0),
            ("setupMJ", 1, 500),
            ("wallMs", (0, 7, 0), np.nan),
            ("mJ", (2, 3, 0), -1),
        ):
            with self.subTest(key=key):
                bad = panel()
                bad[key][index] = value
                with self.assertRaises(ValueError):
                    costs.summarize(bad, self.hits)
        self.hits[1] = 0
        with self.assertRaises(ValueError):
            costs.summarize(self.raw, self.hits)

    def test_json_output_only(self):
        other = panel()
        other["wallMs"][0] = 1.0
        fake = {8957: self.raw, 8958: other, 8960: {"hits": np.tile(self.hits, (2, 1))}}
        stdout = io.StringIO()
        with (
            patch.object(costs.data, "read", side_effect=fake.__getitem__) as read,
            patch.object(costs.data.io, "save") as save,
            redirect_stdout(stdout),
        ):
            costs.main()
        save.assert_not_called()
        self.assertCountEqual([c.args[0] for c in read.call_args_list], fake.keys())
        report = json.loads(stdout.getvalue())
        self.assertIn("post hoc", report["analysis"])
        rows = report["models"]
        self.assertEqual(rows["qwen"]["comparisons"]["plain"]["firstSustainedBatch"], 4)
        self.assertIsNone(rows["gemma"]["comparisons"]["plain"]["firstSustainedBatch"])
