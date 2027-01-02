"""Synthetic checks for strict, matched slope validation criteria."""

import json
import unittest

import numpy as np
from rtm_repair_memodaydory_slope_metrics import DIRECT, evaluate


def _fixture():
    y = np.tile([True, False, True, True, False, True, False, False], (8, 1))
    bits = np.tile(y, (11, 1, 1))
    bits[:, 0, 0] ^= True
    bits[:, 1, 1] ^= True
    bits[2] = y
    costs = np.full((3, 11, 8), 20, dtype=np.int64)
    costs[:, 2] = np.arange(1, 9)
    baseline = np.full_like(costs, 100)
    peak = baseline + 32
    peak[:, 2] = 120
    return {
        "bits": bits,
        "sent": np.zeros_like(bits),
        "strong": np.zeros_like(bits),
        "layout": np.arange(32, dtype=np.int64).reshape(8, 4),
        "ns": costs,
        "peak": peak,
        "baseline": baseline,
    }, y


class TestSlopeMetrics(unittest.TestCase):
    def test_full_pass_and_descriptive_values(self):
        raw, y = _fixture()
        raw["strong"][9, 0, 0] = True
        raw["sent"][9, 0, 1] = True
        raw["amplitude"] = np.zeros((11, 8, 8), np.float32)
        raw["amplitude"][2, 3, :2] = 1
        raw["final"] = raw["bits"].astype(np.float32)
        raw["gate"] = np.zeros((11, 8, 4), np.float32)
        raw["gate"][2, 0, 0] = 1
        raw["gate"][2, 0, 1] = 1
        result = evaluate(raw, y)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["direct"], [0, 3, 4, 5, 6, 8, 9, 10])
        self.assertTrue(result["superior"])
        self.assertEqual(result["hits"][2], 64)
        self.assertEqual(
            result["candidateByScenario"]["activeWrites"], [0, 0, 0, 2, 0, 0, 0, 0]
        )
        self.assertEqual(
            result["candidateByScenario"]["changedMargins"], [1, 1, 0, 0, 0, 0, 0, 0]
        )
        self.assertEqual(result["both"][0], 30)
        self.assertEqual(result["scenarioHits"][0], [7, 7, 8, 8, 8, 8, 8, 8])
        self.assertEqual(result["leaveOneOut"], [1, 1, 2, 2, 2, 2, 2, 2])
        self.assertEqual(result["totalNs"][0][2], 36)
        self.assertAlmostEqual(result["medianSeconds"][0][2] * 1e9, 4.5)
        self.assertAlmostEqual(result["p95Seconds"][0][2] * 1e9, 7.65)
        self.assertAlmostEqual(result["overallPerCorrect"][2] * 1e9, 36 / 64)
        self.assertEqual(result["remaining"][9], 62)
        self.assertEqual(result["sentCorrect"][9], 1)
        self.assertEqual(result["strongCorrect"][9], 0)
        self.assertEqual(result["cells"]["en"]["hits"][0], 30)
        self.assertEqual(result["cells"]["ko"]["hits"][0], 32)
        self.assertEqual(result["cells"]["gateRight"]["pairs"], 1)
        self.assertEqual(result["cells"]["gateWrong"]["pairs"], 1)
        self.assertEqual(result["cells"]["conflict"]["pairs"], 16)
        self.assertEqual(result["cells"]["overall"]["fixedPairs"][0], 2)

    def test_loo_can_fail_against_second_best(self):
        raw, y = _fixture()
        raw["bits"][10] = y
        raw["bits"][10, 6, :3] ^= True
        result = evaluate(raw, y)
        self.assertTrue(result["accuracy"])
        self.assertEqual(result["bestDirect"], 0)
        self.assertFalse(result["robust"])
        self.assertEqual(result["leaveOneOut"][6], 0)
        self.assertFalse(result["superior"])

    def test_shuffle_is_not_batch_id(self):
        raw, y = _fixture()
        raw["layout"][0, 1], raw["layout"][1, 0] = 4, 1
        result = evaluate(raw, y)
        self.assertEqual(result["scenarioHits"][0][:2], [6, 8])
        self.assertEqual(result["cells"]["en"]["hits"][0], 31)
        self.assertEqual(result["cells"]["ko"]["hits"][0], 31)
        self.assertFalse(result["robust"])

    def test_accuracy_all_and_costs_direct_only(self):
        for arm in (1, 7):
            raw, y = _fixture()
            raw["ns"][:, arm, :] = 1
            raw["peak"][:, arm, :] = 101
            self.assertTrue(evaluate(raw, y)["superior"])
            raw["bits"][arm] = y
            result = evaluate(raw, y)
            self.assertFalse(result["accuracy"])
            self.assertTrue(result["robust"])
            self.assertFalse(result["superior"])

    def test_single_tie_drops_each_gate(self):
        for arm in DIRECT:
            for kind in ("time", "peak", "extra"):
                with self.subTest(arm=arm, kind=kind):
                    raw, y = _fixture()
                    if kind == "time":
                        raw["ns"][2, arm, :] = raw["ns"][2, 2, ::-1]
                    elif kind == "peak":
                        raw["peak"][2, arm, :] = 120
                        raw["baseline"][2, arm, :] = 90
                    else:
                        raw["baseline"][2, arm, :] = 112
                    result = evaluate(raw, y)
                    self.assertFalse(result[kind])
                    self.assertFalse(result["superior"])
                    for other in {"time", "peak", "extra"} - {kind}:
                        self.assertTrue(result[other])

    def test_extra_is_matched_and_sum_uses_python_int(self):
        raw, y = _fixture()
        raw["baseline"][0, 2, 0] = 50
        raw["ns"][0, 3] = np.iinfo(np.int64).max
        raw["bits"][8] = ~y
        result = evaluate(raw, y)
        self.assertEqual(result["extraBytes"][0][2], 70)
        self.assertFalse(result["extra"])
        self.assertTrue(result["time"])
        self.assertEqual(result["totalNs"][0][3], 8 * (2**63 - 1))
        self.assertIsNone(result["perCorrect"][0][8])
        self.assertIsNone(result["overallPerCorrect"][8])
        json.dumps(result, allow_nan=False)

    def test_reject_malformed(self):
        for key in ("ns", "peak", "baseline", "bits", "sent", "strong", "layout"):
            raw, y = _fixture()
            with self.assertRaises(ValueError):
                evaluate({k: v for k, v in raw.items() if k != key}, y)
            with self.assertRaises(ValueError):
                evaluate({**raw, key: raw[key].astype(float)}, y)
        raw, y = _fixture()
        raw["layout"][3] = 0
        with self.assertRaises(ValueError):
            evaluate(raw, y)
        for key in ("ns", "baseline", "peak"):
            raw, y = _fixture()
            raw[key][0, 0, 0] = 0
            with self.assertRaises(ValueError):
                evaluate(raw, y)


if __name__ == "__main__":
    unittest.main()
