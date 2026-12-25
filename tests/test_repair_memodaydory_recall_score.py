"""Strict paired comparisons only on simulated predictions."""

import json
import unittest

import numpy as np
from rtm_repair_memodaydory_mistake_prepare import design, targets
from rtm_repair_memodaydory_recall_cost import verify
from rtm_repair_memodaydory_recall_score import detail, evaluate, observations


class StrictComparison(unittest.TestCase):
    def setUp(self):
        self.layout = design(5176)[1]
        self.yes, self.conflict, self.english = targets(5176)
        scores = np.tile(np.where(self.yes, 1, -1).astype(np.float32), (10, 1, 1, 1))
        for j in range(10):
            if j != 2:
                scores[j, :, :, 0][np.isin(self.layout, (0, 4))] *= -1
        ns = np.full((3, 10, 8), 200, dtype=np.int64)
        peak = np.full_like(ns, 1000)
        ns[:, 2] = 180
        peak[:, 2] = 900
        self.raw = {
            "scores": scores,
            "ns": ns,
            "peak": peak,
            "baseline": np.full_like(ns, 500),
        }

    def results(self):
        scores = json.loads(
            json.dumps(evaluate(self.raw, self.yes, self.layout), allow_nan=False)
        )
        self.assertTrue(verify(self.raw, self.yes, self.layout, scores))
        return scores

    def test_strict(self):
        result = self.results()
        self.assertTrue(result["superior"])
        self.assertEqual(result["leaveOneOut"], [1, 1] + [2] * 6)
        for name, value, g in (
            ("ns", 200, "time"),
            ("peak", 1000, "peak"),
            ("baseline", 400, "extra"),
        ):
            before = self.raw[name].copy()
            self.raw[name][2, 2] = value
            self.assertFalse(self.results()[g])
            self.assertFalse(self.results()["superior"])
            self.raw[name] = before

    def test_ties_and_influence(self):
        self.raw["scores"][0, :, :, 0][self.layout == 4] *= -1
        self.assertTrue(self.results()["accuracy"])
        self.assertFalse(self.results()["robust"])
        self.raw["scores"][9] = self.raw["scores"][2]
        self.assertFalse(self.results()["accuracy"])

    def test_observations(self):
        numeric = self.layout // 2 % 2 == 0
        index = np.zeros((8, 4), int)
        index[numeric] = np.arange(16) // 4
        index[~numeric] = np.arange(16) // 4
        signal = index != 0
        rows = []
        for num, i in zip(numeric.ravel(), index.ravel(), strict=True):
            a, b = [(110, 110), (110, 111), (120, 121), (130, 140)][i]
            rows.append(
                [
                    "2 h?" if num else "OK?",
                    f"ok {a} min",
                    ("ok" if num or i == 0 else "slow") + f" {b} min",
                ]
            )
        widths = np.full((8, 8), 64)
        raw = {
            "shared": numeric & (index == 0),
            "near": numeric & (index == 1),
            "boundary": numeric & (index == 2),
            "numeric": numeric,
            "signal": signal,
            "briefLengths": widths - np.repeat(numeric, 2, axis=1),
            "isolatedLengths": np.stack([widths, widths]),
        }
        self.assertEqual(observations(raw, rows, self.layout)["tokens"], 4064)
        raw["signal"] = ~signal
        with self.assertRaises(ValueError):
            observations(raw, rows, self.layout)

    def test_replay(self):
        numeric = self.layout // 2 % 2 == 0
        zeros = np.zeros((10, 8, 4), dtype=np.float32)
        self.raw.update(
            raw=zeros,
            gate=zeros,
            numeric=numeric,
            signal=numeric,
            shared=numeric & False,
            near=numeric & False,
            boundary=numeric & False,
        )
        result = detail(self.raw, self.yes, self.conflict, self.english, self.layout)
        self.assertTrue(result["crossing"]["restored"])
        self.assertEqual(result["cells"]["abstain"]["pairs"], 32)
        json.dumps(result, allow_nan=False)
