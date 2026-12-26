"""Exhaustive checks of hindsight thresholds with ties."""

import json
import unittest
from itertools import product

import numpy as np
import rtm_record_thresholds as trial


class Thresholds(unittest.TestCase):
    def test_brute_force(self):
        rng = np.random.default_rng(1133)
        for _ in range(128):
            s = rng.integers(0, 8, size=12)
            labels, idx = np.unique(s, return_inverse=True)
            g = rng.normal(size=12)
            n, curve, unlimited = trial.envelope(s, g, 8)
            ref = np.zeros(9)
            self.assertEqual(n, len(labels))
            for actions in product((0, 1), repeat=n):
                k = np.count_nonzero(np.diff(actions))
                gain = (g * np.array(actions)[idx]).mean()
                ref[k:] = np.maximum(ref[k:], gain)
            np.testing.assert_allclose(curve, ref, rtol=0, atol=1e-12)
            self.assertAlmostEqual(unlimited, ref[-1])

    def test_no_false_separation(self):
        _, curve, ceiling = trial.envelope(np.zeros(2), np.array([-1.0, 1.0]))
        np.testing.assert_array_equal(curve, 0.0)
        self.assertEqual(ceiling, 0.0)

    def test_reversal(self):
        s = np.arange(4)
        g = np.array([-0.8, 0.4, 0.7, -0.6])
        a = trial.compare(s, g, 0.25)
        self.assertEqual(a["firstAtTarget"], 2)
        self.assertAlmostEqual(a["gain"][2], 0.275)


def load_saved(stem):
    return json.loads((trial.root / f"rtm-autoresearch-{stem}.json").read_bytes())


class PreservedControls(unittest.TestCase):
    def test_replay(self):
        original = load_saved("1007-internal")
        bound = load_saved("1133-thresholds")
        reports = [
            ("1019-internal", "1015-calibration", 6),
            ("1028-internal", "1027-pairs", 10),
            ("1034-internal", "1033-invariant", 0),
        ]
        for key, source, count in reports:
            doc = load_saved(key)
            ref = load_saved(source)
            controls = ref.get("pairs", ref)["brier"]
            self.assertEqual(doc["original"], trial.trial.digest(original))
            for m, row in doc["models"].items():
                self.assertEqual(row["sha256"], original["models"][m]["sha256"])
                self.assertTrue(row["valid"])
                self.assertEqual({k: row["brier"][k] for k in controls}, controls)
                if doc["run"] != 1034:
                    self.assertEqual(len(row["brier"]), len(controls) + count)
                else:
                    self.assertEqual(len(row["brier"]), len(bound["controls"]) + 5)
                    self.assertEqual(
                        {k: row["brier"][k] for k in bound["controls"]},
                        bound["controls"],
                    )
                    self.assertIn("internal_opposite", row["brier"])
                    self.assertAlmostEqual(
                        row["vs"]["apply"]["all"]["gain"],
                        bound["rows"][m]["sign"],
                        places=12,
                    )
