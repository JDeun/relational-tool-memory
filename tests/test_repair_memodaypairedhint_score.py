"""Synthetic checks of reference-dependent performance and setup costs."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaypairedhint_score as score

eq = np.testing.assert_array_equal


def measurements():
    return {
        "wallMs": np.full((7, 64, 4), 12.0),
        "peakExtra": np.full((7, 64, 4), 500),
        "mJ": np.tile([100, 1100], (7, 8, 1)),
        "setupMs": np.full(64, 8.0),
        "setupMJ": np.array([500, 1500]),
        "setupPeak": np.array(500),
        "gate": np.arange(64) % 2,
    }


class PairedHintScoreTest(unittest.TestCase):
    def setUp(self):
        self.raw = [measurements(), measurements()]
        self.raw[1]["gate"][:] = 0
        self.truth = {"target": np.indices((64, 4)).sum(0) % 2}
        self.pred = np.tile(self.truth["target"], (2, 7, 1, 1))
        self.pred[:, :, :, 1] ^= 1
        self.pred[:, 3] = self.truth["target"]
        self.lock = {"pred": self.pred}

    def result(self):
        return score.summarize(self.raw, self.lock, self.truth)

    def test_report_setup_charged_once_even_if_gate_closed(self):
        sources = {8957: self.raw[0], 8958: self.raw[1], 8959: self.lock}
        with (
            patch.object(score.data, "PINS", {n: str(n) for n in range(8955, 8960)}),
            patch.object(score.data, "read", side_effect=sources.__getitem__),
            patch.object(score.data, "labels", return_value=self.truth),
        ):
            meta, out = score.report()
        self.assertEqual(meta["run"], 8960)
        self.assertEqual(meta["seed"], 895502)
        eq(out["gateCount"], [32, 0])
        eq(out["hits"][0], [192, 192, 192, 256, 192, 192, 192])
        eq(out["deltaHits"], 256 - out["hits"])
        eq(out["ciHits"][..., 0], out["deltaHits"])
        eq(out["ciHits"][..., 1], out["deltaHits"])
        eq(out["p95"], 12)
        eq(out["wallMs"], 3072)
        eq(out["goodput"], 1000 * out["hits"] / 3072)
        eq(out["joulesPerCorrect"], 8 / out["hits"])
        for arm in range(7):
            setup = arm in range(1, 6)
            hits = out["hits"][:, arm]
            eq(out["coldGoodput"][:, arm], 1000 * hits / (3072 + 512 * setup))
            eq(out["coldJoulesPerCorrect"][:, arm], (8 + setup) / hits)
        eq(out["passed"], True)
        eq(out["efficient"], True)

    def test_paired_questions_and_six_hit_threshold(self):
        self.pred[:, 5] = self.truth["target"]
        self.pred[0, 5, :2, :3] ^= 1
        self.pred[1, 5, :12:2, 0] ^= 1
        out = self.result()
        eq(out["deltaHits"][:, 5], 6)
        draws = np.random.default_rng(895502).integers(32, size=(4096, 32))
        for model, sampled in enumerate((6 * (draws == 0), draws < 6)):
            bounds = np.quantile(sampled.sum(1), [0.025, 0.975])
            eq(out["ciHits"][model, 5], bounds)
        eq(out["passed"], [False, True])
        eq(out["efficient"], [False, True])
        self.pred[1, 5, 10, 0] ^= 1
        eq(self.result()["passed"], False)

    def test_early_only_gates_efficiency_and_tied_goodput_loses(self):
        self.pred[0, 6] = self.truth["target"]
        self.raw[1]["setupMs"][:] = 16
        out = self.result()
        eq(out["passed"], True)
        eq(out["coldGoodput"][1, 3], out["coldGoodput"][1, 0])
        eq(out["efficient"], False)

    def test_separate_peak_maximum_and_energy(self):
        self.raw[0]["setupPeak"] = np.array(501)
        self.raw[0]["peakExtra"][1, 0, 3] = 550
        self.raw[1]["setupMJ"][1] += 2000
        out = self.result()
        eq(out["peak"][0, 3], 500)
        eq(out["coldPeak"][0], [500, 550, 501, 501, 501, 501, 500])
        eq(out["passed"], True)
        eq(out["efficient"], False)

    def test_p95_uses_only_service_times(self):
        self.raw[0]["wallMs"][3, :4] = 12.1
        out = self.result()
        eq(out["p95"][:, 3], [12.1, 12.0])
        eq(out["efficient"], [False, True])

    def test_invalid_measurements_and_empty_denominators(self):
        for key, idx, value in (
            ("mJ", (4, 7), [1, 1]),
            ("mJ", (6, 3), [-1, 2]),
            ("setupMJ", 1, 499),
            ("setupMs", 0, np.nan),
            ("wallMs", (1, 0, 0), 0),
            ("peakExtra", (3, 1, 0), -5),
            ("setupPeak", (), -1),
            ("gate", 0, 2),
        ):
            with self.subTest(key=key, index=idx):
                self.raw[0] = measurements()
                self.raw[0][key][idx] = value
                with self.assertRaises(ValueError):
                    self.result()
        self.raw[0] = measurements()
        self.pred[1, 2] = 1 - self.truth["target"]
        with self.assertRaisesRegex(ValueError, "Zero hits"):
            self.result()
