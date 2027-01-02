"""Synthetic joint checks of the type decision and all layer-42 traces."""

import unittest

import numpy as np
import rtm_repair_memodaydory_divide_score as score
from rtm_repair_memodaydory_divide_check import check
from test_repair_memodaydory_divide_check import card, fixture


def synthetic():
    raw, args, w = fixture()
    card(raw, args)
    raw["lengths"] = np.full((2, 8, 8), 24, dtype=np.int64)
    raw["position"] = np.full((8, 8), 15, dtype=np.int64)
    raw["spans"] = np.tile(
        np.array([[[2, 4], [7, 9]], [[7, 9], [2, 4]]], np.int64), (8, 4, 1, 1)
    )
    raw["isolatedLengths"] = np.full((2, 8, 8), 19, dtype=np.int64)
    raw["briefLengths"] = raw["isolatedLengths"][1] - raw["numeric"].repeat(2, axis=1)
    raw["h42"].fill(0)
    raw["h42"][..., 0] = 1
    raw["vectors"].fill(0)
    raw["diag"].fill(0)
    raw["diag"][..., 1] = -raw["shared"].astype(np.float32).repeat(2, axis=1)
    raw["diag"][..., 2] = 0.05
    return raw, args, w


class TypeDecision(unittest.TestCase):
    def test_saved_and_recomputed_scores(self):
        raw, args, w = synthetic()
        yes, conflict, english, _ = args
        trace = score.diagnostics(raw)
        self.assertEqual(trace["earlyRows"], [64, 0, 48, 16, 24, 48, 48, 48])
        primary = score.evaluate(raw, yes, conflict, english)
        self.assertTrue(primary["superior"])
        result = check(raw, *args, primary, w)
        self.assertTrue(result["reproduced"])
        cells = score.partitions(raw, yes, conflict, english)
        self.assertGreater(cells["numeric"]["fixedByCandidate"][9], 0)
        self.assertEqual(cells["other"]["fixedByCandidate"][9], 0)
        for arm in (19, 22, 24, 26):
            clone = raw["scores"].copy()
            clone[arm] = clone[18]
            self.assertFalse(
                score.evaluate({**raw, "scores": clone}, yes, conflict, english)[
                    "superior"
                ]
            )

    def test_late_edit_on_every_new_path(self):
        raw, _, _ = synthetic()
        for idx in range(4, 8):
            for key in ("vectors", "diag", "h42"):
                original = raw[key][idx, 0, 0, 1]
                raw[key][idx, 0, 0, 1] += 1
                with self.subTest(key=key, idx=idx), self.assertRaises(AssertionError):
                    score.diagnostics(raw)
                raw[key][idx, 0, 0, 1] = original
