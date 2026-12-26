"""Hand-specified synthetic pulse scorecards with no generated assignments."""

import unittest
from copy import deepcopy

import numpy as np
from rtm_repair_memodaydory_pulse_check import check


class PulseCheck(unittest.TestCase):
    def setUp(self):
        conflict = np.tile([True, True, False, False], (8, 1))
        english = np.tile([True, False, True, False], (8, 1))
        yes = np.ones((8, 4, 2), bool)
        yes[..., 1] = ~conflict
        order = np.tile(np.arange(12), (8, 1))
        self.inputs = (yes, conflict, english, order)
        # Each correct batch for one type contributes four hits, two per language.
        counts = [[20, 20] for _ in range(12)]
        counts[0] = counts[11] = [16, 16]
        counts[5], counts[6], counts[9] = [0, 0], [24, 8], [24, 24]
        hits = list(map(sum, counts))
        right = np.zeros((12, 8, 4, 2), bool)
        for i, (a, b) in enumerate(counts):
            right[i, : a // 4, :2] = True
            right[i, : b // 4, 2:] = True
        # Zero is the negative answer, including when the target is negative.
        scores = (right == yes).astype(np.float32)
        unit = [100] * 12
        unit[1], unit[9] = 120, 126
        peaks = [100] * 12
        peaks[9] = 105
        self.raw = {
            "scores": scores,
            "ns": np.outer(np.array(unit, np.int64) * 10**6, np.arange(1, 9)),
            "peak": np.repeat(np.array(peaks, np.int64)[:, None], 8, 1) * 2**20,
            "baseline": np.full((12, 8), 90 * 2**20, np.int64),
            "lengths": np.full((8, 8), 16, np.int64),
            "order": order.copy(),
        }
        self.card = {
            "hits": hits,
            "byType": counts,
            "language": [[h // 2, h // 2] for h in hits],
            "corrected": [[max(0, v - 16) for v in row] for row in counts],
            "harmed": [[max(0, 16 - v) for v in row] for row in counts],
            "seconds": [36 * u / 1000 for u in unit],
            "perCorrect": [
                36 * u / (1000 * h) if h else None
                for u, h in zip(unit, hits, strict=True)
            ],
            "medianSeconds": [4.5 * u / 1000 for u in unit],
            "p95Seconds": [7.65 * u / 1000 for u in unit],
            "minSeconds": [u / 1000 for u in unit],
            "maxSeconds": [8 * u / 1000 for u in unit],
            "peakMiB": peaks,
            "extraMiB": [p - 90 for p in peaks],
            "bestDirect": 2,
            "hybridGain": -8,
            "improved": True,
            "moreCorrect": True,
            "betterThanPrior": True,
            "aboveLast": True,
            "aboveReversed": True,
            "cost": True,
            "superior": True,
        }

    def test_exact_cost_boundary_and_direct_tie(self):
        self.assertEqual(
            check(self.raw, *self.inputs, self.card), {**self.card, "reproduced": True}
        )
        # The time and memory ratios are exactly 21/20. A single additional
        # nanosecond or byte must fail the corresponding integer gate.
        for key in ("peak", "ns"):
            data, card = deepcopy(self.raw), deepcopy(self.card)
            data[key][9, 1] += 1
            if key == "peak":
                card["peakMiB"][9] += 1 / 2**20
                card["extraMiB"][9] += 1 / 2**20
            else:
                card["seconds"][9] += 1e-9
                card["perCorrect"][9] += 1e-9 / 48
            card["cost"] = card["superior"] = False
            self.assertTrue(check(data, *self.inputs, card)["reproduced"])

    def test_strict_controls_and_type_safety(self):
        for i, key in ((4, "betterThanPrior"), (8, "aboveLast"), (10, "aboveReversed")):
            data, card = deepcopy(self.raw), deepcopy(self.card)
            data["scores"][i] = data["scores"][9]
            for metric in ("hits", "byType", "corrected", "harmed", "language"):
                card[metric][i] = card[metric][9]
            card["perCorrect"][i] = card["seconds"][i] / 48
            card[key] = card["superior"] = False
            self.assertTrue(check(data, *self.inputs, card)["reproduced"])
        # The candidate still gains four overall, but loses four conflicts.
        self.raw["scores"][7, :7, :2] = self.inputs[0][:7, :2]
        self.raw["scores"][7, 4:, 2:] = ~self.inputs[0][4:, 2:]
        self.card["hits"][7] = 44
        self.card["byType"][7] = [28, 16]
        self.card["corrected"][7] = [12, 0]
        self.card["language"][7] = [22, 22]
        self.card["perCorrect"][7] = 3.6 / 44
        self.card["improved"] = self.card["superior"] = False
        self.assertTrue(check(self.raw, *self.inputs, self.card)["reproduced"])

    def test_invalid_capture_and_summary(self):
        for name in self.card:
            with self.subTest(name=name), self.assertRaises(ValueError):
                check(self.raw, *self.inputs, {**self.card, name: "altered"})
        for key, value in (
            ("scores", np.nan),
            ("lengths", 0),
            ("ns", -1),
            ("peak", 1),
            ("order", 1),
        ):
            data = deepcopy(self.raw)
            data[key].flat[0] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                check(data, *self.inputs, self.card)
        self.card["perCorrect"][5] = 0
        with self.assertRaises(ValueError):
            check(self.raw, *self.inputs, self.card)
