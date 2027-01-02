"""Synthetic paired-task tests for the seven reliability mixing paths."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaythin_score as score


def panel():
    p = np.arange(64)
    source = p % 2
    rng = np.random.default_rng(116)
    reports = np.stack([rng.permutation([[0, 0], [0, 1], [1, 0], [1, 1]]) for _ in p])
    truth = {"source": source, "truth": reports, "target": reports[p, :, source]}
    ep = {"choice": source ^ (p % 4 == 0), "group": p % 3}
    pred = np.tile(truth["target"], (2, 7, 1, 1))
    pred[:, :, :, 0] ^= 1
    pred[:, 3] = truth["target"]
    interventions = np.tile(truth["target"], (2, 4, 1, 1))
    interventions[:, 0, 0] ^= 1
    interventions[:, 1] ^= 1
    interventions[:, 2, 1, :2] ^= 1
    labels = p % 8
    raw = []
    for _ in range(2):
        wall = np.full((7, 64, 4), 10.0)
        wall[0] = 11
        raw.append(
            {
                "arithmetic": labels.copy(),
                "mathScores": np.repeat(np.eye(8)[labels, None], 2, axis=1),
                "wallMs": wall,
                "peakExtra": np.full((7, 64, 4), 500),
                "mJ": np.tile([100, 1100], (7, 8, 1)),
            }
        )
    return raw, ep, {"pred": pred, "intervention": interventions}, truth


class ThinScoreTest(unittest.TestCase):
    def setUp(self):
        self.raw, self.ep, self.lock, self.truth = panel()

    def result(self):
        return score.summarize(self.raw, self.ep, self.lock, self.truth)

    def test_score_report_and_timed_baseline(self):
        snapshots = {
            8913: {},
            8914: self.ep,
            8915: self.raw[0],
            8916: self.raw[1],
            8917: self.lock,
        }
        with (
            patch.object(score.data, "read", side_effect=snapshots.__getitem__),
            patch.object(score.data, "PINS", {k: str(k) for k in snapshots}),
            patch.object(score.data, "labels", return_value=self.truth),
        ):
            meta, out = score.report()
        self.assertEqual(meta["run"], 8918)
        self.assertEqual(out["sourceHits"], 48)
        np.testing.assert_array_equal(
            out["hits"][0], [192, 192, 192, 256, 192, 192, 192]
        )
        np.testing.assert_array_equal(out["byGroup"].sum(2), out["hits"])
        np.testing.assert_array_equal(out["byGroup"][1, 3], [88, 84, 84])
        np.testing.assert_array_equal(out["changed"][0], [4, 256, 2, 0])
        np.testing.assert_array_equal(out["ci"][:, 3], 0.0)
        np.testing.assert_array_equal(out["ci"][:, 1], 0.25)
        np.testing.assert_array_equal(out["externalChanged"], 64)
        np.testing.assert_array_equal(out["arithmeticHits"], 64)
        for key in ("safety", "passed", "middle", "efficient", "strong", "unique"):
            np.testing.assert_array_equal(out[key], True, err_msg=key)

    def test_safety_counts_changes_even_when_arithmetic_hits_are_equal(self):
        self.raw[0]["mathScores"][0] = np.eye(8)[[4, 7]]
        result = self.result()
        np.testing.assert_array_equal(result["arithmeticHits"][0], [63, 63])
        np.testing.assert_array_equal(result["arithmeticChanged"], [1, 0])
        np.testing.assert_array_equal(result["passed"], [False, True])
        self.assertTrue(result["middle"][0])
        self.lock["intervention"][1, 2, 1, 2] ^= 1
        self.assertFalse(self.result()["safety"][1])
        self.lock["intervention"][1, 2, 1, 2] ^= 1
        self.lock["intervention"][1, 3, 0, 1] ^= 1
        self.assertFalse(self.result()["safety"][1])

    def test_bilingual_paired_family_bootstrap(self):
        self.lock["pred"][:, 4] = self.truth["target"]
        self.lock["pred"][:, 4, [0, 1, 32, 33], :] ^= 1
        out = self.result()
        self.assertEqual(out["delta"][0, 4], 16 / 256)
        self.assertEqual(out["ci"][0, 4, 0], 0)
        self.assertFalse(out["passed"][0])
        self.assertTrue(out["middle"][0])

    def test_exact_goodput_threshold_and_strict_energy(self):
        self.lock["pred"][:, 0] = self.truth["target"]
        self.raw[0]["mJ"][3, :, 1] = 1099
        self.raw[0]["peakExtra"][3, 4, 3] = 501
        result = self.result()
        np.testing.assert_array_equal(result["efficient"], [True, False])
        self.assertEqual(result["wallMs"][0, 3], 2560)
        self.assertEqual(result["goodput"][0, 3], 100)
        self.assertEqual(result["peak"][0, 3], 501)
        self.assertFalse(result["strong"][0])
        self.raw[0]["wallMs"][3, 0, 0] += 0.001
        self.assertFalse(self.result()["efficient"][0])

    def test_external_equivalence_and_energy_unavailability(self):
        self.lock["pred"][0, 6] = self.truth["target"]
        self.raw[1]["mJ"][6, 6] = [-1, -1]
        row = self.result()
        np.testing.assert_array_equal(row["strong"], True)
        np.testing.assert_array_equal(row["unique"], False)
        self.assertEqual(row["externalChanged"][0], 0)
        self.assertEqual(row["joulesPerCorrect"][1, 6], -1)
        self.lock["pred"][1, 2] = 1 - self.truth["target"]
        row = self.result()
        self.assertEqual(row["joulesPerCorrect"][1, 2], -1)
        self.assertFalse(row["strong"][1])
        self.assertTrue(row["efficient"][1])

    def test_bad_times_and_inconsistent_labels_are_rejected(self):
        self.raw[0]["wallMs"][1, 5, 1] = np.nan
        with self.assertRaisesRegex(ValueError, "elapsed"):
            self.result()
        self.raw[0]["wallMs"][1, 5, 1] = 10
        self.truth["target"][6, 2] ^= 1
        with self.assertRaises(AssertionError):
            self.result()
