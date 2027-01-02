"""Post-replay guard and grouping tests on artificial margins."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from rtm_repair_memodaydory_offsetaudit import _limits, _require_reports, compare


def example():
    layout = np.arange(32).reshape(4, 8).T.copy()
    old = np.ones((28, 8, 4, 2), np.float32)
    new = np.ones((32, 8, 4, 2), np.float32)
    new[8] = -1
    new[21, layout // 4 == 2] = -1
    new[28:] = new[[2, 7, 15, 20]] + np.float32(0.8)
    return old, new, new[21] > 0, layout


class OffsetReplay(unittest.TestCase):
    def test_matched_format_and_scenario_exclusion(self):
        data = compare(*example())
        self.assertEqual(len(data), 8)
        for i, row in enumerate(data):
            self.assertEqual(row["oldRows"], 128 if i % 2 else 64)
            self.assertEqual(row["newRTM"], 8 if i < 4 else 21)
            a = row["slices"]
            self.assertEqual(len(a), 9)
            self.assertEqual(a[0]["rows"], 64)
            self.assertEqual(a[0]["measuredDisagreement"], 64 if i < 4 else 8)
            self.assertEqual(a[0]["firstBestAccuracy"], 0)
            self.assertEqual(a[0]["firstExactMatch"], row["oldRows"] if i < 4 else -1)
            for j, c in enumerate(a[1:]):
                self.assertEqual(c["omittedScenario"], j)
                self.assertEqual(c["rows"], 56)
                self.assertEqual(c["measuredErrors"], 0 if j == 2 else 8)

    def test_prior_costs_and_unattainable_targets(self):
        prior = np.array([0, -1], np.float32)
        target = np.array([True, False])
        current = np.array([0, 1], np.float32)
        rtm = np.array([False, True])
        shifted = current + np.float32(0.8)
        d = _limits(prior, target, current, rtm, rtm, shifted)
        self.assertEqual(d["firstExactMatch"], 1)
        self.assertEqual(d["firstAtLeastRTM"], 1)
        self.assertEqual(d["curve"], [[0, 1, 1, 1, 1], [1, 0, 1, 0, 1]])
        d = _limits(prior, target, current, ~rtm, ~rtm, shifted)
        self.assertEqual(d["firstAtLeastRTM"], -1)
        self.assertEqual(d["firstExactMatch"], -1)
        self.assertEqual(d["firstBestImitation"], 0)

    def test_bad_cases(self):
        old, new, t, layout = example()
        with self.assertRaises(ValueError):
            compare(old, new, t, layout % 31)
        with self.assertRaises(ValueError):
            compare(old, new, t.astype(np.int64), layout)
        new[28, 0, 0, 0] += 0.01
        with self.assertRaises(ArithmeticError):
            compare(old, new, t, layout)
        old[15, 0, 0, 0] = -2
        with self.assertRaisesRegex(ArithmeticError, "Old controls"):
            compare(old, new, t, layout)

    def test_requires_all_three_saved_reports_and_matching_seal(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            check = {"hits": [1], "seal": "one", "reproduced": True}
            for name in ("scores", "check", "detail"):
                with self.assertRaises(FileNotFoundError):
                    _require_reports(path, "one")
                (path / f"{name}.json").write_text(json.dumps(check))
            self.assertEqual(_require_reports(path, "one"), check)
            with self.assertRaises(ValueError):
                _require_reports(path, "two")
            (path / "scores.json").write_text('{"hits":[0]}')
            with self.assertRaises(ValueError):
                _require_reports(path, "one")
