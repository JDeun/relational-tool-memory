"""Synthetic replay of R8979 with both exact-threshold and uneven worlds."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayalignment_score as scoring
import rtm_repair_memodayalignment_verify as audit

eq = np.testing.assert_array_equal


def capture():
    wall = np.full((6, 64, 4), 12.0)
    wall[2] = 8.0
    return {
        "wallMs": wall,
        "peakExtra": np.full(wall.shape, 100),
        "mJ": np.tile([2**54, 2**54 + 1000], (6, 8, 1)),
    }


class AlignmentAuditTest(unittest.TestCase):
    def setUp(self):
        source = np.indices((3, 128, 64)).sum(0) % 2
        target = np.indices((3, 128, 64, 4)).sum(0) % 2
        self.truth = {"source": source, "target": target}
        choice = np.tile(source[:, :, None], (2, 1, 1, 6, 1))
        pred = np.tile(target[:, :, None], (2, 1, 1, 6, 1, 1))
        # Each comparison wins by exactly half a source and one answer.
        for k in (0, 1, 3, 4):
            choice[:, :, :64, k, 0] ^= 1
            pred[:, :, :, k, 0, 0] ^= 1
        # Identifiable timed world. Control 4 ties in timed hits only.
        pred[:, 1, 0, :, -2:] ^= 1
        pred[:, 1, 0, 4, 0, 0] ^= 1
        pred[:, 1, 1, 4, 0, 1] ^= 1
        self.raw = [capture(), capture()]
        self.lock = {"choice": choice, "pred": pred}

    def check(self):
        result = scoring.summarize(self.raw, self.lock, self.truth)
        return audit.verify(self.raw, self.lock, self.truth, result)

    def test_both_quality_requirements_and_timed_subset(self):
        result = self.check()
        self.assertEqual(len(result), 17)
        eq(result["timedHits"][0], [247, 247, 248, 247, 248, 248])
        eq(result["deltaSource"][1, 2], [0.5, 0.5, 0, 0.5, 0.5, 0])
        eq(result["delta"][0, 1], [1, 1, 0, 1, 1, 0])
        eq(result["strong"], True)
        eq(result["efficient"], True)
        self.assertAlmostEqual(result["goodput"][0, 2], 248 / 2.048)
        self.assertAlmostEqual(result["joulesPerCorrect"][0, 2], 8 / 248)

        self.lock["choice"][0, 0, 0, 0, 0] ^= 1
        self.lock["pred"][1, 0, 0, 1, 0, 0] ^= 1
        self.lock["choice"][1, 1, 1, 3, 0] ^= 1
        result = self.check()
        eq(result["passed"], [[False, True, True], [False, True, True]])
        eq(result["strong"], [[False, True, True], [False, False, True]])
        eq(result["efficient"], [True, False])

    def test_lower_bounds_can_veto_either_metric(self):
        # Preserve both means but concentrate the entire advantage in one world.
        choice = self.lock["choice"]
        choice[0, 2, :, 4] = self.truth["source"][2]
        choice[0, 2, 0, 4] ^= 1
        pred = self.lock["pred"]
        pred[1, 2, :, 3] = self.truth["target"][2]
        pred[1, 2, 0, 3, :32] ^= 1
        result = self.check()
        eq(result["deltaSource"][0, 2, 4], 0.5)
        eq(result["delta"][1, 2, 3], 1)
        eq(result["ciSource"][0, 2, 4, 0], 0)
        eq(result["ci"][1, 2, 3, 0], 0)
        eq(result["passed"], True)
        eq(result["strong"][:, 2], False)

    def test_unequal_goodput_and_other_costs(self):
        self.raw[0]["wallMs"][4] = 8
        self.raw[1]["mJ"][4, 0, 1] -= 1
        eq(self.check()["efficient"], False)
        self.raw[0]["wallMs"][4] = 12
        self.raw[1]["mJ"][4, 0, 1] += 1
        self.raw[1]["peakExtra"][3] = 99
        wall = self.raw[0]["wallMs"][2].ravel()
        wall[242:] = 11
        wall[243:] = 15
        result = self.check()
        eq(result["p95"][0, 2], 12.0)
        eq(result["efficient"], [True, False])
        wall[242] += 1e-6
        eq(self.check()["efficient"], False)

    def test_zero_hits_and_invalid_telemetry(self):
        result = self.check()
        for key, index, invalid in (
            ("mJ", (0, 7, 0), -1),
            ("mJ", (2, 5, 1), 2**54),
            ("peakExtra", (0, 1, 2), -1),
            ("wallMs", (5, 4, 3), np.nan),
        ):
            with self.subTest(key=key):
                row = capture()
                row[key][index] = invalid
                with self.assertRaisesRegex(ValueError, key):
                    audit.verify([row, self.raw[1]], self.lock, self.truth, result)
        self.lock["pred"][0, 1, 0, 3] = 1 - self.truth["target"][1, 0]
        with self.assertRaisesRegex(ValueError, "nonzero timed hits"):
            audit.verify(self.raw, self.lock, self.truth, result)

    def test_corrupt_metrics_and_mocked_report(self):
        rng = np.random.default_rng(991)
        self.lock["pred"][1] ^= rng.integers(2, size=self.lock["pred"][1].shape)
        result = scoring.summarize(self.raw, self.lock, self.truth)
        source = {
            8973: {"seeds": np.arange(128)},
            8975: self.raw[0],
            8976: self.raw[1],
            8977: self.lock,
            8978: result,
        }
        pins = {k: str(k) for k in (8948, *source)}
        with (
            patch.object(audit.data, "read", side_effect=source.__getitem__),
            patch.object(audit.data, "labels", return_value=self.truth) as labels,
            patch.object(audit.data, "PINS", pins),
        ):
            meta, outputs = audit.report()
        self.assertEqual(meta["run"], 8979)
        self.assertEqual(meta["sources"], list(pins.values()))
        labels.assert_called_once_with(source[8973]["seeds"])
        eq(outputs["reproduced"], [True, True])
        for key in ("passed", "strong", "efficient"):
            eq(outputs[key], result[key])
        for key in ("deltaSource", "ci", "timedHits", "strong", "efficient"):
            with self.subTest(key=key):
                v = result[key]
                bad = ~v if v.dtype.kind == "b" else v + 1
                with self.assertRaisesRegex(AssertionError, key):
                    audit.verify(self.raw, self.lock, self.truth, result | {key: bad})
