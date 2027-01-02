"""Exercise the 33-way score, replay and input parser on toy data only."""

import unittest

import numpy as np
import rtm_repair_memodaydory_digit_score as score
from rtm_repair_memodaydory_digit_check import check
from test_repair_memodaydory_divide_score import synthetic as before


def synthetic():
    raw, (yes, conflict, english, _), frozen = before()
    near = raw["near"] = raw["signal"] & raw["numeric"] & ~conflict
    boundary = raw["boundary"] = raw["numeric"] & conflict & english
    for key in ("scores", "peak", "baseline", "ns"):
        raw[key] = np.concatenate([raw[key], raw[key][:6].copy()])
    for key in ("h42", "vectors", "diag", "early"):
        raw[key] = np.concatenate([raw[key], raw[key][[1, 1, 1]]])
    raw["diag"][8, :, :, 1][near.repeat(2, axis=1)] = -1
    raw["diag"][9, :, :, 1][(near | boundary).repeat(2, axis=1)] = -1
    s = raw["scores"]
    s[27] = s[8]
    s[28] = s[27]
    s[28, boundary] *= -1
    for k, i in enumerate((2, 24, 26, 8), 29):
        s[k] = np.where(
            (near | raw["shared"])[..., None], s[i].mean(-1, keepdims=True), s[i]
        )
    order = raw["order"] = np.tile(np.arange(33, dtype=np.int64), (8, 1))
    return raw, (yes, conflict, english, order), frozen


class DigitScore(unittest.TestCase):
    def test_audited_paths(self):
        raw, args, weights = synthetic()
        trace = score.diagnostics(raw)
        self.assertEqual(trace["contractedPairs"], [4] * 8 + [8, 12, 4])
        report = score.evaluate(raw, *args[:3])
        self.assertFalse(report["superior"])
        self.assertTrue(check(raw, *args, report, weights)["reproduced"])
        by = score.partitions(raw, *args[:3])
        for key in ("near", "otherNumeric", "boundary", "shared"):
            self.assertEqual(by[key]["rows"], 8)
        for idx in (8, 9, 10):
            for key in ("vectors", "diag", "h42", "early"):
                raw[key][idx, 0, 0, 1] += 1
                with (
                    self.subTest(key=key, idx=idx),
                    self.assertRaises((ValueError, AssertionError)),
                ):
                    score.diagnostics(raw)
                raw[key][idx, 0, 0, 1] -= 1

    def test_strict_gates_and_cost(self):
        raw, args, _ = synthetic()
        s = raw["scores"]
        s[:] = np.where(args[0], 1, -1)
        s[:, 0, 1, 0] *= -1
        s[27, 0, 1, 0] *= -1
        raw["ns"].fill(100)
        raw["peak"].fill(100_000_000)
        self.assertTrue(score.evaluate(raw, *args[:3])["superior"])
        for j in range(33):
            if j != 27:
                s[j, 0, 1, 0] *= -1
                with self.subTest(j=j):
                    self.assertFalse(score.evaluate(raw, *args[:3])["superior"])
                s[j, 0, 1, 0] *= -1
        raw["peak"][27, 0] = 105_000_001
        self.assertFalse(score.evaluate(raw, *args[:3])["cost"])

    def test_independent_prefix_observation(self):
        rows = [
            ("Run for more than 2 s?", "A 2011 ms", "B 2012 ms"),
            ("거리 3 m 초과", "A 300 cm", "B 301 cm"),
            ("Below 2 h?", "A 123 min", "B 123 min"),
            ("색상이 노란색인가요?", "A 30 s", "B 31 s"),
            ("Below 2 min?", "A 151 s", "B 149 s"),
        ]
        self.assertEqual(
            score.observed(rows).tolist(),
            [
                [False, False, True, False, False],
                [True, False, False, False, False],
                [False, True, False, False, False],
            ],
        )
        with self.assertRaises(ValueError):
            score.observed([("Below 2 min?", "A 151 ms", "B 149 s")])
