"""Fabricated 19-path captures for strict accuracy and per-repeat resource gates."""

import json
import unittest

import numpy as np
from rtm_repair_memodaydory_flow_metrics import CANDIDATE, DIRECT, evaluate


def fixture():
    y = np.tile([False, True, True, True, True, False, False, False], (8, 1))
    bits = np.tile(y, (19, 1, 1))
    bits[:, 0, 0] ^= True
    bits[:, 1, 1] ^= True
    bits[11] = y
    ns = np.full((3, 19, 8), 25, np.int64)
    ns[:, 11] = np.arange(1, 9)
    baseline = np.full_like(ns, 100)
    peak = baseline + 30
    peak[:, 11] = 120
    return {
        "bits": bits,
        "strong": np.zeros_like(bits),
        "sent": np.zeros_like(bits),
        "layout": np.arange(32).reshape(8, 4),
        "ns": ns,
        "peak": peak,
        "baseline": baseline,
    }, y


class TestFlowMetrics(unittest.TestCase):
    def test_full_pass_grouped_metrics_and_timing(self):
        raw, y = fixture()
        raw["strong"][9, 0, 0] = True
        raw["sent"][9, 0, 1] = True
        raw["final"] = raw["bits"].astype(np.float32)
        raw["signal"] = raw["layout"] % 4 != 0
        raw["numeric"] = raw["layout"] % 4 < 2
        self.assertEqual(CANDIDATE, 11)
        self.assertEqual(DIRECT, (0, 3, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16))
        result = evaluate(raw, y)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        self.assertTrue(result["superior"])
        self.assertEqual(result["direct"], list(DIRECT))
        self.assertEqual(result["hits"][11], 64)
        self.assertEqual(result["both"][11], 32)
        self.assertEqual(result["both"][18], 30)
        self.assertEqual(result["scenarioHits"][0], [7, 7, 8, 8, 8, 8, 8, 8])
        self.assertEqual(result["scenarioBoth"][18], [3, 3, 4, 4, 4, 4, 4, 4])
        self.assertEqual(result["leaveOneOutByDirect"], [[1, 1, 2, 2, 2, 2, 2, 2]] * 12)
        self.assertEqual(
            result["candidateByScenario"]["changedMargins"], [1, 1, 0, 0, 0, 0, 0, 0]
        )
        self.assertEqual(result["totalNs"][0][11], 36)
        self.assertAlmostEqual(result["medianSeconds"][0][11] * 1e9, 4.5)
        self.assertAlmostEqual(result["p95Seconds"][0][11] * 1e9, 7.65)
        self.assertAlmostEqual(result["overallPerCorrect"][11] * 1e9, 36 / 64)
        self.assertEqual(result["remaining"][9], 62)
        self.assertEqual(result["sentCorrect"][9], 1)
        self.assertEqual(result["strongCorrect"][9], 0)
        cells = result["cells"]
        self.assertEqual(cells["overall"]["fixedPairs"][18], 2)
        self.assertEqual(cells["overall"]["lost"][2], 0)
        self.assertEqual(cells["en"]["hits"][12], 30)
        self.assertEqual(cells["ko"]["hits"][12], 32)
        self.assertEqual(cells["conflict"]["pairs"], 16)
        self.assertEqual(cells["category"]["pairs"], 16)
        self.assertEqual(cells["noSignal"]["pairs"], 8)
        self.assertEqual(cells["api"]["fixed"][3], 2)
        self.assertEqual(cells["framework"]["hits"][17], 16)
        self.assertNotIn("soft", cells)

    def test_no_margin_for_exits(self):
        raw, y = fixture()
        raw["strong"][11, 0, 0] = True
        raw["sent"][11, 1, 1] = True
        raw["final"] = raw["bits"].astype(np.float32)
        self.assertEqual(
            evaluate(raw, y)["candidateByScenario"]["changedMargins"], [0] * 8
        )

    def test_subthreshold_is_separate_from_hard_gate_and_activity(self):
        raw, y = fixture()
        relation = np.zeros((19, 8, 4), dtype=np.float32)
        below = np.nextafter(np.float32(0.25), np.float32(0))
        relation[11, 0] = [below, -0.125, 0.25, -0.25]
        relation[11, 2, 0] = -0.5
        relation[2, :, :] = 0.125
        raw["raw"] = relation
        raw["gate"] = np.where(np.abs(relation) >= 0.25, relation, np.float32(0))
        raw["amplitude"] = np.zeros((19, 8, 8), np.float32)
        raw["amplitude"][11, 0, :2] = 0.02
        result = evaluate(raw, y)
        cells = result["cells"]
        self.assertEqual(cells["soft"]["pairs"], 2)
        self.assertEqual(cells["soft"]["hits"][11], 4)
        self.assertEqual(cells["soft"]["fixed"][2], 1)
        self.assertEqual(cells["use"]["pairs"], 3)
        self.assertEqual(cells["abstain"]["pairs"], 29)
        self.assertEqual(cells["gateRight"]["pairs"], 2)
        self.assertEqual(cells["gateWrong"]["pairs"], 1)
        self.assertEqual(
            result["candidateByScenario"]["activeWrites"], [2, 0, 0, 0, 0, 0, 0, 0]
        )

    def test_reselection_and_shuffled_groups(self):
        raw, y = fixture()
        raw["bits"][16] = y
        raw["bits"][16, 6, :3] ^= True
        result = evaluate(raw, y)
        self.assertEqual(result["bestDirect"], 0)
        self.assertTrue(result["accuracy"])
        self.assertFalse(result["robust"])
        self.assertEqual(result["leaveOneOut"][6], 0)
        self.assertFalse(result["superior"])
        raw, y = fixture()
        raw["layout"][0, 1], raw["layout"][1, 0] = 4, 1
        result = evaluate(raw, y)
        self.assertEqual(result["scenarioHits"][0][:2], [6, 8])
        self.assertEqual(result["cells"]["en"]["hits"][0], 31)
        self.assertEqual(result["cells"]["ko"]["hits"][0], 31)
        self.assertFalse(result["robust"])

    def test_accuracy_includes_every_arm_but_resources_only_direct(self):
        for arm in range(19):
            if arm == 11:
                continue
            raw, y = fixture()
            if arm not in DIRECT:
                raw["ns"][:, arm] = 1
                raw["peak"][:, arm] = 101
                self.assertTrue(evaluate(raw, y)["superior"])
            raw["bits"][arm] = y
            result = evaluate(raw, y)
            self.assertFalse(result["accuracy"])
            self.assertEqual(result["robust"], arm not in DIRECT)
            self.assertFalse(result["superior"])

    def test_single_resource_tie_in_each_comparison_fails(self):
        for r in range(3):
            for index, arm in enumerate(DIRECT):
                for key in ("time", "peak", "extra"):
                    raw, y = fixture()
                    if key == "time":
                        raw["ns"][r, arm] = raw["ns"][r, 11, ::-1]
                    elif key == "peak":
                        raw["peak"][r, arm] = 120
                        raw["baseline"][r, arm] = 90
                    else:
                        raw["baseline"][r, arm] = 110
                    result = evaluate(raw, y)
                    self.assertFalse(result["superior"])
                    passes = result["passesByRepeatAndDirect"]
                    self.assertFalse(passes[key][r][index])
                    for name, table in passes.items():
                        self.assertEqual(result[name], key != name)
                        self.assertEqual(np.count_nonzero(table), 36 - int(name == key))

    def test_peak_minus_own_baseline_unrounded_sums_and_no_hits(self):
        raw, y = fixture()
        raw["baseline"][1, 11, 3] = 50
        raw["ns"][2, 14] = np.iinfo(np.int64).max
        raw["bits"][18] = ~y
        result = evaluate(raw, y)
        self.assertEqual(result["extraBytes"][1][11], 70)
        self.assertFalse(result["extra"])
        self.assertTrue(result["time"])
        self.assertEqual(result["totalNs"][2][14], 8 * (2**63 - 1))
        self.assertIsNone(result["perCorrect"][0][18])
        self.assertIsNone(result["overallPerCorrect"][18])
        json.dumps(result, allow_nan=False)

    def test_invalid_inputs(self):
        for key in ("ns", "baseline", "peak", "strong", "sent", "bits", "layout"):
            raw, y = fixture()
            for bad in (None, raw[key].astype(float), raw[key][..., :-1]):
                with self.assertRaises(ValueError):
                    evaluate({**raw, key: bad}, y)
        for key in ("gate", "raw"):
            raw, y = fixture()
            for bad in (
                np.zeros((11, 8, 4), np.float32),
                np.full((19, 8, 4), np.nan, np.float32),
            ):
                with self.assertRaises(ValueError):
                    evaluate({**raw, key: bad}, y)
        raw, y = fixture()
        raw["sent"][18, 0, 1] = raw["strong"][18, 0, 1] = True
        with self.assertRaises(ValueError):
            evaluate(raw, y)
