"""Synthetic checks of the bridge decision gates and full-read controls."""

import json
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_bridge_score as score
from test_repair_memodaydory_bridge_check import toy


def counters():
    ns = np.full((3, 12, 8), 20, dtype=np.int64)
    ns[:, 2] = 5
    ns[:, 11] = 15
    peak = np.full_like(ns, 100)
    peak[:, 2] = 90
    return {"ns": ns, "peak": peak, "baseline": np.full_like(ns, 80)}


def perfect():
    raw = counters()
    bits = np.zeros((12, 8, 8), dtype=bool)
    bits[2] = True
    bits[3] = bits[11] = True
    for arm in (3, 11):
        bits[arm, 0, 0] = bits[arm, 4, 0] = False
    raw["bits"] = bits
    return raw, np.ones((8, 4, 2), dtype=bool), np.arange(32).reshape(4, 8).T


def trial():
    values, w, theta = toy()
    raw = {k: np.concatenate((v, v[:1], v[:1])) for k, v in values.items()}
    raw.update(counters())
    raw["phase"] = np.zeros((3, 8, 7, 4), dtype=np.int64)
    raw["order"] = np.tile(np.arange(12), (3, 8, 1))
    for key, shape in (
        ("lengths", (2, 8, 8)),
        ("isolatedLengths", (2, 8, 8)),
        ("briefLengths", (8, 8)),
        ("position", (8, 8)),
        ("spans", (8, 8, 2, 2)),
    ):
        raw[key] = np.ones(shape, dtype=np.int64)
    raw["numeric"] = np.tile([True, True, False, False], (8, 1))
    raw["signal"] = np.ones((8, 4), dtype=bool)
    raw["signal"][:4, 0] = raw["signal"][4:, 3] = False
    raw["shared"] = raw["numeric"] & ~raw["signal"]
    raw["near"] = np.zeros((8, 4), dtype=bool)
    raw["near"][4:, 0] = True
    raw["boundary"] = np.zeros((8, 4), dtype=bool)
    raw["boundary"][:4, 1] = True
    raw["probe"] = np.zeros((8, 8), dtype=np.float32)
    raw["probe"][:, 0:6:2] = np.log(3.0)
    for i in range(8):
        for j in range(4):
            sl = slice(2 * j, 2 * j + 2)
            a, b = raw["h42"][0, i, sl]
            g = -1 if raw["shared"][i, j] else (0.5 if j < 3 else 0.0)
            raw["raw"][1, i, j] = raw["gate"][1, i, j] = g
            cap = 0.05 * min(np.linalg.norm(a), np.linalg.norm(b))
            half = (a - b) / 2
            first = g * min(1, cap / max(np.linalg.norm(half), 1e-30)) * half
            raw["delta"][1, i, sl] = first, -first
            if raw["signal"][i, j] and not raw["numeric"][i, j]:
                raw["final"][10:, i, sl] += np.float32(0.4)
            if raw["shared"][i, j] or raw["near"][i, j]:
                raw["final"][11, i, sl] = raw["final"][10, i, sl].mean()
    raw["bits"][10:] = raw["final"][10:] > 0
    return raw, w, theta, raw["order"].copy()


class BridgeScores(unittest.TestCase):
    def test_strict_gates_and_time_tiebreak(self):
        raw, yes, layout = perfect()
        result = score.evaluate(raw, yes, layout)
        self.assertTrue(result["superior"])
        self.assertEqual(result["bestDirect"], 11)
        self.assertEqual(result["leaveOneOut"], [1, 1, 2, 2, 2, 2, 2, 2])
        self.assertEqual(result["perCorrect"][0][2], 40 / 1e9 / 64)
        self.assertIsNone(result["perCorrect"][0][0])
        self.assertEqual(result["extraBytes"][0][2], 10)
        self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))
        raw["ns"][:, 3] = raw["ns"][:, 11]
        self.assertEqual(score.evaluate(raw, yes, layout)["bestDirect"], 3)
        raw["bits"][9] = True
        self.assertFalse(score.evaluate(raw, yes, layout)["accuracy"])

    def test_one_situation_loss_and_single_repeat_ties(self):
        raw, yes, layout = perfect()
        raw["bits"][11, 4, 0] = True
        result = score.evaluate(raw, yes, layout)
        self.assertTrue(result["accuracy"])
        self.assertFalse(result["robust"])
        self.assertFalse(result["superior"])
        for name in ("time", "peak", "extra"):
            raw, yes, layout = perfect()
            if name == "time":
                raw["ns"][2, 10] = 5
            if name == "peak":
                raw["peak"][2, 8] = 90
                raw["baseline"][2, 8] = 70
            if name == "extra":
                raw["baseline"][2, 4] = 90
            result = score.evaluate(raw, yes, layout)
            self.assertFalse(result[name])
            self.assertFalse(result["superior"])
            self.assertTrue(
                all(result[k] for k in ("time", "peak", "extra") if k != name)
            )

    def test_counters_and_interpolated_percentile(self):
        raw, yes, layout = perfect()
        raw["ns"][0, 2] = np.arange(1, 9) * 10**9
        raw["ns"][2, 3] = np.iinfo(np.int64).max
        result = score.evaluate(raw, yes, layout)
        self.assertEqual(result["totalNs"][2][3], 8 * int(np.iinfo(np.int64).max))
        self.assertEqual(result["medianSeconds"][0][2], 4.5)
        self.assertAlmostEqual(result["p95Seconds"][0][2], 7.65)
        raw["peak"][1, 3, 0] = 1
        with self.assertRaises(ValueError):
            score.evaluate(raw, yes, layout)

    def test_rule_and_two_category_controls(self):
        raw, w, t, order = trial()
        audit = score.check(raw, w, t, order)
        self.assertTrue(audit["verified"])
        self.assertEqual(audit["averagedPairs"], 8)
        self.assertEqual(audit["categoryOffsets"], 12)
        for name, index in (
            ("probe", (0, 2)),
            ("raw", (1, 0, 0)),
            ("delta", (1, 0, 0, 0)),
            ("tail", (10, 0, 0)),
            ("h42", (11, 1, 3, 0)),
            ("final", (10, 0, 4)),
            ("final", (11, 4, 0)),
            ("gate", (10, 1, 2)),
            ("bits", (11, 1, 2)),
            ("strong", (10, 0, 0)),
            ("order", (1, 4, 0)),
        ):
            a = raw[name]
            old = a[index]
            a[index] = not old if a.dtype == bool else old + 1
            with self.subTest(name=name, index=index), self.assertRaises(ValueError):
                score.check(raw, w, t, order)
            a[index] = old
        with self.assertRaises(ValueError):
            score.check({**raw, "phase": raw["phase"][:1]}, w, t, order)

    def test_paired_counts_include_exits(self):
        raw, *_ = trial()
        layout = np.arange(32).reshape(8, 4)
        yes = np.zeros((8, 4, 2), dtype=bool)
        yes[:, :2, 1] = True
        yes[::2, 2:] = True
        conflict = yes[:, :, 0] != yes[:, :, 1]
        # The pure paired helpers need no historical panel endpoints.
        with patch.dict(
            sys.modules,
            {
                "rtm_repair_memodaydory_replicate": SimpleNamespace(CONFIG=()),
                "rtm_repair_memodaydory_sentinelscore": SimpleNamespace(endpoints=None),
            },
        ):
            detail = score.detail(raw, yes, conflict, layout % 2 == 0, layout)
        expected = score.evaluate(raw, yes, layout)
        self.assertEqual(detail["paired"]["hits"], expected["hits"])
        self.assertEqual(detail["relative"]["hits"], expected["hits"])
        self.assertEqual(detail["cells"]["overall"]["pairs"], 32)
        self.assertEqual(detail["cells"]["overall"]["hits"], expected["hits"])
